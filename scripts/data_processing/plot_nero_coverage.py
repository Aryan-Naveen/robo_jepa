"""State-space coverage of the Nero put_in_bin demos: every recorded TCP path with the bin's bounding box.

Four panels: the paths projected on a camera frame, a top view, and two side views (across and along the bin's
arm-side wall), all with the bin box from scene_calibration.json. Demos that go straight to above the bin ("direct")
and the others are drawn in two colours; dots mark where each path starts and ends.

    python scripts/data_processing/plot_nero_coverage.py --data ../data/nero_put_in_bin --out reports/nero_coverage
"""

import argparse
import csv
import json
import os

import cv2
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

DIRECT, OTHER, BIN, INK, INK2 = "#257de0", "#f47230", "#191919", "#191919", "#666666"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="../data/nero_put_in_bin")
    p.add_argument("--out", default="reports/nero_coverage")
    p.add_argument("--frame", default=None, help="background image (default: scene_calibration_work/demo_009_first.png)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    c = json.load(open(os.path.join(args.data, "scene_calibration.json")))
    K, Rm, t = np.array(c["K"]), np.array(c["R_base_to_cam"]), np.array(c["t_base_to_cam"])
    foot, table_z, rim_z = np.array(c["bin_footprint_xy"]), c["table_z"], c["bin_rim_z"]
    centre = foot.mean(0)
    mids = (foot + np.roll(foot, -1, axis=0)) / 2
    wall = mids[int(np.argmax(mids[:, 1]))]  # the wall on the arm's side (as in visualize_cem_bin.Scene)
    out = (wall - centre) / np.linalg.norm(wall - centre)
    along = np.array([-out[1], out[0]])
    if along[0] < 0:
        along = -along  # positive = base +x

    def project(xyz):
        uv = (xyz @ Rm.T + t) @ K.T
        return uv[:, :2] / uv[:, 2:3]

    with open(os.path.join(args.data, "dataset_index.csv")) as f:
        rows = list(csv.DictReader(f))
    demos = []
    for r in rows:
        with h5py.File(os.path.join(args.data, r["path"], "data.h5")) as h:
            demos.append((r["path"], r["direct"] == "1", h["trajectory/observation/robot_state/cartesian_position"][:, :3]))
    n_direct = sum(d for _, d, _ in demos)
    allp = np.concatenate([x for _, _, x in demos])
    print(f"{len(demos)} demos ({n_direct} direct), {len(allp)} frames")
    print("xyz min", np.round(allp.min(0), 3), "max", np.round(allp.max(0), 3))
    starts, ends = np.array([x[0] for _, _, x in demos]), np.array([x[-1] for _, _, x in demos])
    print("start xyz min", np.round(starts.min(0), 3), "max", np.round(starts.max(0), 3), "std", np.round(starts.std(0), 3))
    print("end   xyz min", np.round(ends.min(0), 3), "max", np.round(ends.max(0), 3), "std", np.round(ends.std(0), 3))

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.titlelocation": "left"})
    fig, axs = plt.subplots(2, 2, figsize=(15, 10.5), gridspec_kw={"width_ratios": [1.25, 1]})
    (a_img, a_top), (a_side, a_front) = axs

    # views: function xyz -> 2-D, and the bin outline in that view
    u_of = lambda x: (x[:, :2] - wall) @ out  # to the right of the arm-side wall (negative: over the bin)
    v_of = lambda x: (x[:, :2] - centre) @ along
    fu, fv = (foot - wall) @ out, (foot - centre) @ along
    box = lambda lo, hi: np.array([[lo, table_z], [hi, table_z], [hi, rim_z], [lo, rim_z]])
    views = [
        (a_top, lambda x: x[:, :2], foot, "Top view", "base x (m)", "base y (m)"),
        (a_side, lambda x: np.stack([u_of(x), x[:, 2]], 1), box(fu.min(), fu.max()), "Side view, across the bin (as the camera sees it)",
         "distance to the right of the bin's arm-side wall (m)", "height, base z (m)"),
        (a_front, lambda x: np.stack([v_of(x), x[:, 2]], 1), box(fv.min(), fv.max()), "Side view, along the bin",
         "position along the bin's arm-side wall, from the bin centre (m)", "height, base z (m)"),
    ]
    for ax, f2, poly, title, xl, yl in views:
        ax.add_patch(Polygon(poly, closed=True, fc="#efefef", ec=BIN, lw=2, zorder=1))
        for _, d, x in sorted(demos, key=lambda q: q[1], reverse=True):  # the fewer non-direct paths on top
            q = f2(x); col = DIRECT if d else OTHER
            ax.plot(q[:, 0], q[:, 1], color=col, lw=0.8, alpha=0.4, zorder=2 if d else 3)
            ax.plot(*q[0], "o", ms=4, mfc="white", mec=col, mew=1, zorder=4)
            ax.plot(*q[-1], "o", ms=4, mfc=col, mec="white", mew=0.5, zorder=5)
        ax.text(*poly.mean(0), "bin", color=INK, ha="center", va="center", zorder=6)
        ax.set_aspect("equal"); ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    a_side.axhline(table_z, color="#9c9c9c", lw=1, zorder=0); a_front.axhline(table_z, color="#9c9c9c", lw=1, zorder=0)
    a_side.invert_xaxis()  # the bin on the left, as in the image
    a_side.text(a_side.get_xlim()[0], table_z, " table", color=INK2, ha="left", va="bottom", fontsize=9)

    # camera frame
    frame = args.frame or os.path.join(args.data, "scene_calibration_work", "demo_009_first.png")
    img = cv2.cvtColor(cv2.imread(frame), cv2.COLOR_BGR2RGB)
    a_img.imshow(img, alpha=0.75)
    for _, d, x in sorted(demos, key=lambda q: q[1], reverse=True):
        uv = project(x); col = DIRECT if d else OTHER
        a_img.plot(uv[:, 0], uv[:, 1], color=col, lw=0.8, alpha=0.45)
        a_img.plot(*uv[0], "o", ms=3.5, mfc="white", mec=col, mew=0.9)
        a_img.plot(*uv[-1], "o", ms=3.5, mfc=col, mec="white", mew=0.5)
    cu = project(np.array([[x, y, z] for z in (table_z, rim_z) for x, y in foot]))
    for i in range(4):
        for a, b in ((i, (i + 1) % 4), (4 + i, 4 + (i + 1) % 4), (i, i + 4)):
            a_img.plot(cu[[a, b], 0], cu[[a, b], 1], color="white", lw=4, solid_capstyle="round")
            a_img.plot(cu[[a, b], 0], cu[[a, b], 1], color=BIN, lw=2, solid_capstyle="round")
    a_img.set_xlim(0, img.shape[1]); a_img.set_ylim(img.shape[0], 0); a_img.axis("off")
    a_img.set_title("Camera view (TCP paths projected with the scene calibration)")

    handles = [Line2D([], [], color=DIRECT, lw=2, label=f"direct to above the bin ({n_direct})"),
               Line2D([], [], color=OTHER, lw=2, label=f"not direct ({len(demos) - n_direct})"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label="start"),
               Line2D([], [], marker="o", ls="", mfc=INK2, mec="white", label="end"),
               Line2D([], [], color=BIN, lw=2, label="bin bounding box")]
    fig.legend(handles=handles, loc="upper right", ncol=5, frameon=False, bbox_to_anchor=(0.99, 0.965))
    fig.suptitle(f"Nero put_in_bin: TCP paths of all {len(demos)} converted demos", x=0.012, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = os.path.join(args.out, "trajectory_coverage.png")
    fig.savefig(path, dpi=150, facecolor="white")
    print("wrote", path)


if __name__ == "__main__":
    main()
