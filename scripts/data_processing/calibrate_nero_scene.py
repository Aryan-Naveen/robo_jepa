"""Scene calibration for the Nero put_in_bin demos: where the camera is and where the bin is, in the robot base frame.

The bags carry no camera-to-robot transform, so it is recovered from the data:
* up: the normal of the table plane in the aligned depth image;
* yaw and translation: the orange bottle cap, located in 3-D by colour + depth, against the recorded TCP pose (the
  cap's offset in the TCP frame is fitted per demo), over demos with varied motion;
* the bin: its blue pixels with depth, moved into the base frame; footprint rectangle at the rim, table to rim.

Writes <out> (default <dst>/scene_calibration.json) for scripts/finetuning/visualize_cem_bin.py, and check images with
the box and the projected TCP path drawn on a frame.

    python scripts/data_processing/calibrate_nero_scene.py --src /mnt/t7/demos --dst ../data/nero_put_in_bin
"""

import argparse
import json
import os

import cv2
import numpy as np
from mcap_ros2.reader import read_ros2_messages
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

# /camera_f/color/camera_info (1280x720), identical in every bag
K = np.array([[633.2738647460938, 0, 635.4166870117188], [0, 632.4446411132812, 373.48687744140625], [0, 0, 1]])
Kinv = np.linalg.inv(K)


def extract(name, src, work):
    """Cap position in the camera frame (colour + depth) with the TCP pose at the same time, every third frame; and
    the first colour / depth frame."""
    p = os.path.join(src, name, f"{name}_0.mcap")
    col, dep, tcp = [], [], []
    for m in read_ros2_messages(p, topics=["/camera_f/color/compressedd", "/camera_f/aligned_depth_to_color/image_raw", "/nero_right/puppet/tcp_pose"]):
        t, r = m.channel.topic, m.ros_msg
        hs = r.header.stamp.sec + r.header.stamp.nanosec * 1e-9
        if "compressed" in t:
            col.append((hs, cv2.imdecode(np.frombuffer(bytes(r.data), np.uint8), cv2.IMREAD_COLOR)))
        elif "depth" in t:
            dep.append((hs, np.frombuffer(bytes(r.data), np.uint16).reshape(r.height, r.width)))
        else:
            q = r.pose
            tcp.append([hs, q.position.x, q.position.y, q.position.z, q.orientation.x, q.orientation.y, q.orientation.z, q.orientation.w])
    tcp = np.array(tcp)
    out = []
    for i in range(0, len(col), 3):
        hs, im = col[i]
        j = int(np.argmin([abs(d[0] - hs) for d in dep])); d = dep[j][1]
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (3, 140, 140), (18, 255, 255))
        mask[:, :560] = 0  # the orange chair under the table is on the left
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
        if n < 2: continue
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[k, cv2.CC_STAT_AREA] < 300: continue
        ys, xs = np.nonzero(lab == k)
        z = d[ys, xs].astype(float); z = z[z > 0]
        if len(z) < 50: continue
        zc = np.median(z) / 1000.0
        u, v = cent[k]
        pc = zc * np.linalg.inv(K) @ np.array([u, v, 1.0])
        a = int(np.argmin(np.abs(tcp[:, 0] - hs)))
        out.append([i, u, v, stats[k, cv2.CC_STAT_AREA], *pc, *tcp[a, 1:]])
    out = np.array(out)
    np.save(os.path.join(work, f"{name}_corr.npy"), out)
    cv2.imwrite(os.path.join(work, f"{name}_first.png"), col[0][1])
    np.save(os.path.join(work, f"{name}_first_depth.npy"), dep[0][1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="/mnt/t7/demos")
    parser.add_argument("--dst", default="../data/nero_put_in_bin")
    parser.add_argument("--out", default=None)
    parser.add_argument("--bin-demos", default="demo_009,demo_049,demo_109,demo_159", help="first frame: bin unobstructed")
    parser.add_argument("--motion-demos", default="demo_218,demo_225,demo_235,demo_236", help="varied arm motion")
    args = parser.parse_args()
    args.out = args.out or os.path.join(args.dst, "scene_calibration.json")
    work = os.path.join(args.dst, "scene_calibration_work")
    os.makedirs(work, exist_ok=True)
    bin_names = args.bin_demos.split(",")
    names = bin_names + args.motion_demos.split(",")
    for n in names:
        extract(n, args.src, work)

    def backproject(mask, d):
        ys, xs = np.nonzero(mask); z = d[ys, xs] / 1000.0; ok = (z > 0.2) & (z < 2.0)
        return (Kinv @ np.stack([xs[ok], ys[ok], np.ones(ok.sum())])).T * z[ok, None]
    # 1. up direction: the table plane (white, lower part of the image), RANSAC
    tab = []
    for n in bin_names:
        im = cv2.imread(os.path.join(work, f"{n}_first.png")); d = np.load(os.path.join(work, f"{n}_first_depth.npy")); hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (0, 0, 170), (180, 40, 255)); m[:520] = 0
        tab.append(backproject(cv2.erode(m, np.ones((9, 9), np.uint8)), d)[::10])
    tab = np.concatenate(tab); rng = np.random.default_rng(0); best = (0, None)
    for _ in range(500):
        p = tab[rng.choice(len(tab), 3, replace=False)]; nrm = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(nrm) < 1e-9: continue
        nrm /= np.linalg.norm(nrm); inl = np.abs((tab - p[0]) @ nrm) < 0.005
        if inl.sum() > best[0]: best = (inl.sum(), inl)
    P = tab[best[1]]; cen = P.mean(0); nrm = np.linalg.svd(P - cen)[2][2]
    if nrm[1] > 0: nrm = -nrm  # up is towards the top of the image (camera -y)
    print("table inliers", best[0], "of", len(tab), "up in camera frame", np.round(nrm, 3))
    # 2. base -> camera with base z = table normal: yaw, translation and the cap's offset in the TCP frame per demo
    C = [np.load(os.path.join(work, f"{n}_corr.npy")) for n in names]; C = [c[(c[:, 6] > 0.25) & (c[:, 6] < 1.5)] for c in C]
    a = np.cross(nrm, [0, 0, 1.0]); a /= np.linalg.norm(a); b = np.cross(nrm, a)
    def rot(th):
        xb = np.cos(th) * a + np.sin(th) * b
        return np.stack([xb, np.cross(nrm, xb), nrm], axis=1)  # columns: base x, y, z in camera coords
    def resid(x):
        Rm, t, offs = rot(x[0]), x[1:4], x[4:].reshape(-1, 3)
        return np.concatenate([((c[:, 7:10] + R.from_quat(c[:, 10:14]).apply(o)) @ Rm.T + t - c[:, 4:7]).ravel() for c, o in zip(C, offs)])
    sols = [least_squares(resid, np.concatenate([[th], np.zeros(3 + 3 * len(C))]), loss="cauchy", f_scale=0.02) for th in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    s = min(sols, key=lambda s: s.cost); Rm, t = rot(s.x[0]), s.x[1:4]
    r = np.linalg.norm(resid(s.x).reshape(-1, 3), axis=1)
    print("residual median m", np.median(r), "inliers<5cm", (r < 0.05).mean(), "n", len(r)); print("cap offsets", np.round(s.x[4:].reshape(-1, 3), 3).tolist())
    print("R\n", np.round(Rm, 3), "t", np.round(t, 3), "camera in base", np.round(-Rm.T @ t, 3))
    to_base = lambda pc: (pc - t) @ Rm
    table_z = float(np.median(to_base(P)[:, 2])); print("table height in base frame", round(table_z, 3))
    # 3. the bin: blue pixels -> base frame; footprint = min-area rectangle of the rim points, height table..rim
    pts = []
    for n in bin_names:
        im = cv2.imread(os.path.join(work, f"{n}_first.png")); d = np.load(os.path.join(work, f"{n}_first_depth.npy")); hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        m = cv2.morphologyEx(cv2.inRange(hsv, (100, 150, 60), (125, 255, 255)), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n_, lab, st, _ = cv2.connectedComponentsWithStats(m); k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        pts.append(to_base(backproject(cv2.erode((lab == k).astype(np.uint8), np.ones((5, 5), np.uint8)), d)))
    pb = np.concatenate(pts); rim_z = float(np.percentile(pb[:, 2], 99))
    top = pb[pb[:, 2] > rim_z - 0.04]
    med = np.median(top[:, :2], axis=0); dist = np.linalg.norm(top[:, :2] - med, axis=1); top = top[dist < np.percentile(dist, 98)]
    ang = np.radians(cv2.minAreaRect(top[:, :2].astype(np.float32))[2])  # orientation from the thin band at the rim
    ax = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    band = pb[pb[:, 2] > rim_z - 0.08]; q = band[:, :2] @ ax.T
    lo2, hi2 = np.percentile(q, 1, axis=0), np.percentile(q, 99, axis=0)
    foot = np.array([[lo2[0], lo2[1]], [hi2[0], lo2[1]], [hi2[0], hi2[1]], [lo2[0], hi2[1]]]) @ ax
    print("rim z", round(rim_z, 3), "footprint size", np.round(hi2 - lo2, 3), "angle deg", round(float(np.degrees(ang)), 1), "\n", np.round(foot, 3))
    corners = np.array([[x, y, z] for z in (table_z, rim_z) for x, y in foot])
    calib = {"K": K.tolist(), "image_size": [1280, 720], "R_base_to_cam": Rm.tolist(), "t_base_to_cam": t.tolist(), "table_z": table_z,
             "bin_rim_z": rim_z, "bin_footprint_xy": foot.tolist(), "fit_median_residual_m": float(np.median(r)), "calibrated_from": names}
    json.dump(calib, open(args.out, "w"), indent=1)
    def proj(p):
        uv = (p @ Rm.T + t) @ K.T; return uv[:, :2] / uv[:, 2:3]
    for n in bin_names[:2]:
        im = cv2.imread(os.path.join(work, f"{n}_first.png")); uv = proj(corners).astype(int)
        for i in range(4):
            for a_, b_ in ((i, (i + 1) % 4), (4 + i, 4 + (i + 1) % 4), (i, i + 4)):
                cv2.line(im, tuple(uv[a_]), tuple(uv[b_]), (255, 80, 0), 2, cv2.LINE_AA)
        cc = np.load(os.path.join(work, f"{n}_corr.npy"))
        for u, v in proj(cc[:, 7:10]): cv2.circle(im, (int(u), int(v)), 4, (0, 255, 0), -1)
        cv2.imwrite(os.path.join(work, f"check_{n}.png"), im)
        print("check image", os.path.join(work, f"check_{n}.png"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
