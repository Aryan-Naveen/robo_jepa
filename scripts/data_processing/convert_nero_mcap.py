"""Convert Nero right-arm teleop demos (ROS 2 mcap bags) to the RoboJEPA episode format.

Input: one directory per demo, as the recorder writes it::

    <src>/demos.csv                      # one row per demo: demo, description, duration_s, missing_topics, path
    <src>/demo_NNN/demo_NNN_0.mcap       # front RGB (jpeg, 30 Hz), puppet/master joint states and TCP pose (200 Hz)
    <src>/demo_NNN/demo_info.yaml        # message_counts per topic, missing_topics
    <src>/demo_NNN/metadata.yaml         # rosbag2 metadata

Output (docs/data.md)::

    <dst>/dataset_index.csv              # column "path" (+ split, n_frames, duration_s)
    <dst>/dataset_index_{train,val}.csv dirs <dst>/{train,val}/ hold the same episodes as symlinks, one root per split
    <dst>/conversion_report.json         # per-demo checks
    <dst>/demo_NNN/data.h5, front.mp4

State (right arm only), sampled at the camera frames: ``cartesian_position`` = TCP xyz (m) + euler xyz (rad) in the
arm's base frame, ``gripper_position`` = closedness in [0, 1] (1 = closed), i.e. the 7-D layout of the `franka`
state-delta embodiments, which is also what ``WorldModel.step`` integrates at planning time.

    python scripts/data_processing/convert_nero_mcap.py check   --src /mnt/t7/demos
    python scripts/data_processing/convert_nero_mcap.py convert --src /mnt/t7/demos --dst <dst> [--watch-pid PID]
    python scripts/data_processing/convert_nero_mcap.py finalize --src /mnt/t7/demos --dst <dst>
"""

import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np

TOPIC_IMAGE = "/camera_f/color/compressedd"  # sic: the recorder's topic name
TOPIC_TCP = "/nero_right/puppet/tcp_pose"
TOPIC_PUPPET = "/nero_right/puppet/joint_states"
TOPIC_MASTER = "/nero_right/master/joint_states"
TOPICS = [TOPIC_IMAGE, TOPIC_TCP, TOPIC_PUPPET, TOPIC_MASTER]
FPS = 30
OUT_W, OUT_H = 640, 360
VAL_EVERY = 10  # demo index % VAL_EVERY == VAL_EVERY - 1 -> validation


def expected_demos(src):
    with open(os.path.join(src, "demos.csv")) as f:
        return [f"demo_{int(r['demo']):03d}" for r in csv.DictReader(f)]


def check_demo(src, name):
    """Problems with one copied demo dir ([] = complete): the three files, no rsync temp file, and the bag's own
    per-topic message counts equal to those the recorder wrote in demo_info.yaml."""
    import yaml
    from mcap.reader import make_reader

    d = os.path.join(src, name)
    if not os.path.isdir(d):
        return ["directory missing"]
    files = os.listdir(d)
    problems = [f"partial rsync file {f}" for f in files if f.startswith(".")]
    mcap_path = os.path.join(d, f"{name}_0.mcap")
    for f in (f"{name}_0.mcap", "demo_info.yaml", "metadata.yaml"):
        if f not in files:
            problems.append(f"missing {f}")
    if problems:
        return problems
    with open(os.path.join(d, "demo_info.yaml")) as f:
        info = yaml.safe_load(f)
    missing = [t for t in info.get("missing_topics") or [] if t in TOPICS]  # other topics (depth, tf) are not used
    if missing:
        problems.append(f"recorder reported missing topics {missing}")
    try:
        with open(mcap_path, "rb") as f:
            summary = make_reader(f).get_summary()
        counts = {summary.channels[c].topic: n for c, n in summary.statistics.channel_message_counts.items()}
    except Exception as e:  # truncated bag: no footer / summary
        return [f"unreadable mcap ({type(e).__name__}: {e})"]
    for topic, n in info["message_counts"].items():
        if counts.get(topic, 0) != n:
            problems.append(f"{topic}: {counts.get(topic, 0)} messages in bag, {n} in demo_info.yaml")
    for topic in TOPICS:
        if counts.get(topic, 0) == 0:
            problems.append(f"no messages on {topic}")
    return problems


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def read_demo(mcap_path):
    import cv2
    from mcap_ros2.reader import read_ros2_messages

    frames, t_img, tcp, puppet, master = [], [], [], [], []
    for m in read_ros2_messages(mcap_path, topics=TOPICS):
        topic, r = m.channel.topic, m.ros_msg
        if topic == TOPIC_IMAGE:
            img = cv2.imdecode(np.frombuffer(bytes(r.data), np.uint8), cv2.IMREAD_COLOR)  # BGR
            frames.append(cv2.resize(img, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA))
            t_img.append(stamp(r))
        elif topic == TOPIC_TCP:
            p, q = r.pose.position, r.pose.orientation
            tcp.append([stamp(r), p.x, p.y, p.z, q.x, q.y, q.z, q.w])
        elif topic == TOPIC_PUPPET:
            puppet.append([stamp(r)] + list(r.position))
        elif topic == TOPIC_MASTER:
            master.append([stamp(r)] + list(r.position))
    order = np.argsort(t_img)
    return ([frames[i] for i in order], np.array(t_img)[order],
            *(a[np.argsort(a[:, 0])] for a in (np.array(tcp), np.array(puppet), np.array(master))))


def nearest(t_src, t_query):
    i = np.clip(np.searchsorted(t_src, t_query), 1, len(t_src) - 1)
    i = np.where(np.abs(t_src[i - 1] - t_query) <= np.abs(t_src[i] - t_query), i - 1, i)
    return i, np.abs(t_src[i] - t_query)


def write_video(path, frames):
    import av

    with av.open(path, "w") as out:
        stream = out.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = OUT_W, OUT_H, "yuv420p"
        stream.options = {"crf": "17", "g": "6", "bf": "0", "preset": "medium"}  # short GOP: cheap random access
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="bgr24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def convert_demo(src, dst, name):
    import h5py
    from decord import VideoReader
    from scipy.spatial.transform import Rotation

    frames, t_img, tcp, puppet, master = read_demo(os.path.join(src, name, f"{name}_0.mcap"))
    # keep the frames that have proprioception on both sides
    lo, hi = max(tcp[0, 0], puppet[0, 0]), min(tcp[-1, 0], puppet[-1, 0])
    keep = (t_img >= lo - 0.01) & (t_img <= hi + 0.01)
    frames, t_img = [f for f, k in zip(frames, keep) if k], t_img[keep]
    i_tcp, e_tcp = nearest(tcp[:, 0], t_img)
    i_pup, e_pup = nearest(puppet[:, 0], t_img)
    i_mas, _ = nearest(master[:, 0], t_img)
    xyz = tcp[i_tcp, 1:4]
    euler = Rotation.from_quat(tcp[i_tcp, 4:8]).as_euler("xyz")  # scalar-last; q and -q give the same angles
    pup, mas = puppet[i_pup, 1:], master[i_mas, 1:]
    out = os.path.join(dst, name)
    os.makedirs(out, exist_ok=True)
    write_video(os.path.join(out, "front.mp4"), frames)
    n_video = len(VideoReader(os.path.join(out, "front.mp4")))
    with h5py.File(os.path.join(out, "data.h5.tmp"), "w") as h:
        h.create_dataset("cameras/front", data=np.bytes_("front"))
        rs = h.create_group("trajectory/observation/robot_state")
        rs.create_dataset("cartesian_position", data=np.concatenate([xyz, euler], 1).astype(np.float32))
        rs.create_dataset("tcp_quaternion_xyzw", data=tcp[i_tcp, 4:8].astype(np.float32))
        rs.create_dataset("joint_position", data=pup[:, :7].astype(np.float32))
        rs.create_dataset("gripper_width", data=pup[:, 7].astype(np.float32))  # gripper_joint1, m; finalize adds
        act = h.create_group("trajectory/action")                              # gripper_position (closedness)
        act.create_dataset("joint_position", data=mas[:, :7].astype(np.float32))  # leader arm = the command
        act.create_dataset("gripper_width", data=mas[:, 7].astype(np.float32))
        h.create_dataset("trajectory/timestamp", data=t_img)
    os.replace(os.path.join(out, "data.h5.tmp"), os.path.join(out, "data.h5"))
    dt = np.diff(t_img)
    return {
        "n_frames": len(frames), "n_video_frames": n_video, "duration_s": float(t_img[-1] - t_img[0]),
        "frames_dropped_untimed": int((~keep).sum()), "max_frame_gap_s": float(dt.max()),
        "n_frame_gaps": int((dt > 1.5 / FPS).sum()), "max_tcp_sync_err_s": float(e_tcp.max()),
        "max_joint_sync_err_s": float(e_pup.max()), "xyz_start": xyz[0].tolist(), "xyz_end": xyz[-1].tolist(),
        "path_length_m": float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()),
        "gripper_width_min": float(pup[:, 7].min()), "gripper_width_max": float(pup[:, 7].max()),
    }


def load_report(dst):
    path = os.path.join(dst, "conversion_report.json")
    return json.load(open(path)) if os.path.exists(path) else {}


def save_report(dst, report):
    tmp = os.path.join(dst, "conversion_report.json.tmp")
    with open(tmp, "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    os.replace(tmp, os.path.join(dst, "conversion_report.json"))


def pid_alive(pid):
    return pid is not None and os.path.exists(f"/proc/{pid}")


def cmd_check(args):
    names = expected_demos(args.src)
    bad = {n: p for n in names if (p := check_demo(args.src, n))}
    extra = sorted(set(os.path.basename(d) for d in glob.glob(os.path.join(args.src, "demo_*"))) - set(names))
    print(f"{len(names) - len(bad)}/{len(names)} demos complete; {len(extra)} dirs not in demos.csv {extra}")
    for n, p in bad.items():
        print(f"  {n}: {'; '.join(p)}")
    return 1 if bad else 0


def cmd_convert(args):
    os.makedirs(args.dst, exist_ok=True)
    report = load_report(args.dst)
    while True:
        copying = pid_alive(args.watch_pid)  # read before the scan: demos that land during it wait for the next pass
        names = expected_demos(args.src)
        todo = [n for n in names if "n_frames" not in report.get(n, {})]
        progressed = False
        for name in todo:
            problems = check_demo(args.src, name)
            if problems:
                report[name] = {"problems": problems}
                continue
            t0 = time.time()
            try:
                report[name] = convert_demo(args.src, args.dst, name)
            except Exception as e:
                report[name] = {"problems": [f"conversion failed: {type(e).__name__}: {e}"]}
                print(f"{name}: FAILED {e}", flush=True)
                continue
            progressed = True
            r = report[name]
            print(f"{name}: {r['n_frames']} frames, {r['duration_s']:.1f}s, gaps {r['n_frame_gaps']} "
                  f"({time.time() - t0:.1f}s)", flush=True)
            save_report(args.dst, report)
        save_report(args.dst, report)
        done = sum("n_frames" in report.get(n, {}) for n in names)
        if not copying:
            print(f"copy finished: {done}/{len(names)} demos converted", flush=True)
            break
        if not progressed:
            print(f"[{time.strftime('%H:%M:%S')}] waiting for the copy: {done}/{len(names)} converted", flush=True)
            time.sleep(120)
    return cmd_finalize(args)


def cmd_finalize(args):
    import h5py

    names, report = expected_demos(args.src), load_report(args.dst)
    good = [n for n in names if "n_frames" in report.get(n, {})]
    bad = {n: report.get(n, {}).get("problems", ["not converted"]) for n in names if n not in good}
    # closedness in [0, 1] as DROID's gripper: 1 - width / open width. If the gripper never moves in the data (it
    # holds the object throughout) there is no open width to read off it: write a constant 1.0 (closed) instead.
    w_min = min(report[n]["gripper_width_min"] for n in good)
    w_max = max(report[n]["gripper_width_max"] for n in good)
    open_width = args.gripper_open_width
    # (its resting width drifts by a few mm between demos; within a demo it stays within about 1 mm)
    w_range = max(report[n]["gripper_width_max"] - report[n]["gripper_width_min"] for n in good)
    constant = open_width is None and w_range < 5e-3
    if open_width is None:
        open_width = w_max
    # "direct" demos go from the start pose to above the bin and stop there; the rest wander or come back, so their
    # last frame is no goal image. All train the model; only direct ones are probed (val_probe/).
    ends = np.array([report[n]["xyz_end"] for n in good])
    end_median = np.median(ends, axis=0)
    rows = []
    for n in good:
        r = report[n]
        with h5py.File(os.path.join(args.dst, n, "data.h5"), "a") as h:
            rs = h["trajectory/observation/robot_state"]
            closed = np.clip(1.0 - np.array(rs["gripper_width"]) / open_width, 0.0, 1.0).astype(np.float32)
            if constant:
                closed = np.ones_like(closed)
            if "gripper_position" in rs:
                del rs["gripper_position"]
            rs.create_dataset("gripper_position", data=closed[:, None])
            assert rs["cartesian_position"].shape[0] == r["n_frames"]
        if r["n_video_frames"] != r["n_frames"]:
            bad[n] = [f"video has {r['n_video_frames']} frames, state has {r['n_frames']}"]
            continue
        split = "val" if int(n.split("_")[1]) % VAL_EVERY == VAL_EVERY - 1 else "train"
        straight = float(np.linalg.norm(np.array(r["xyz_end"]) - np.array(r["xyz_start"])))
        direct = bool(np.linalg.norm(np.array(r["xyz_end"]) - end_median) < 0.15 and straight > 0.25
                      and r["path_length_m"] < 2.0 * straight)
        rows.append({"path": n, "split": split, "n_frames": r["n_frames"], "duration_s": round(r["duration_s"], 3),
                     "direct": int(direct)})
    for split in ("all", "train", "val", "val_probe"):
        sel = [r for r in rows if split == "all" or r["split"] == split.split("_")[0]
               and (split != "val_probe" or r["direct"])]
        root = args.dst if split == "all" else os.path.join(args.dst, split)
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, "dataset_index.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(sel)
        if split != "all":
            for r in sel:
                link = os.path.join(root, r["path"])
                if not os.path.lexists(link):
                    os.symlink(os.path.join("..", r["path"]), link)
    # demos recorded without camera frames are unusable and dropped on purpose; anything else is a real problem
    dropped = {n: p for n, p in bad.items() if all(TOPIC_IMAGE in x for x in p)}
    bad = {n: p for n, p in bad.items() if n not in dropped}
    summary = {
        "expected": len(names), "converted": len(rows), "dropped_no_camera": sorted(dropped),
        "train": sum(r["split"] == "train" for r in rows),
        "val": sum(r["split"] == "val" for r in rows), "direct": sum(r["direct"] for r in rows),
        "val_probe": sum(r["direct"] and r["split"] == "val" for r in rows),
        "not_direct": [r["path"] for r in rows if not r["direct"]], "gripper_width_range_m": [w_min, w_max],
        "largest_gripper_motion_within_a_demo_m": w_range,
        "gripper_position": "constant 1.0 (gripper never moves)" if constant else f"1 - width / {open_width}",
        "total_frames": sum(r["n_frames"] for r in rows), "total_minutes": sum(r["duration_s"] for r in rows) / 60,
        "demos_with_frame_gaps": [n for n in good if report[n]["n_frame_gaps"]], "problems": bad,
    }
    with open(os.path.join(args.dst, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "convert", "finalize"])
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst")
    parser.add_argument("--watch-pid", type=int, default=None,
                        help="pid of the copy (rsync): keep converting demos as they land until it exits")
    parser.add_argument("--gripper-open-width", type=float, default=None,
                        help="gripper_joint1 value (m) of the fully open gripper; default: the widest seen in the data")
    args = parser.parse_args()
    sys.exit({"check": cmd_check, "convert": cmd_convert, "finalize": cmd_finalize}[args.command](args))
