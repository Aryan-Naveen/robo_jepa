"""Poster block 1: how the planner makes one decision, and where the cost is (ObstacleReach defaults, N = 64).

Numbers are the benchmark's (outputs/e1/1b_*/n0064/config.json; handoff.md 4.2): 64 candidate plans of 2 steps per
CEM iteration, scored 16 at a time by the 1B predictor, refit to the best 16, 4 iterations on the first decision and
2 on each later one; per episode 143 predictor calls against 20 encoder calls. Few words, large type: it is read
from a poster. Coordinates are inches.
  python reports/poster/diagram1.py reports/poster/diagram1"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, WHITE = "#1f1f1f", "#6b6b6b", "#ffffff"
SLATE, GREY, LIGHT = "#39465a", "#b9bcc2", "#dcdde0"
W, H = 11.85, 5.0
FONT = 22 * W / 11  # 22 pt at an 11 inch figure width

out = sys.argv[1]
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, text, fill=LIGHT, color=INK, edge="none", lw=0, ls="solid"):
    """A rounded box with its lower-left corner at (x, y); returns its centre."""
    ax.add_patch(FancyBboxPatch((x + 0.08, y + 0.08), w - 0.16, h - 0.16, boxstyle="round,pad=0.08,rounding_size=0.12",
                                facecolor=fill, edgecolor=edge, linewidth=lw, linestyle=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FONT, color=color, linespacing=1.12)
    return x + w / 2, y + h / 2


def arrow(a, b, color=INK):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=26, linewidth=2.6, color=color,
                                 shrinkA=0, shrinkB=0, capstyle="butt", joinstyle="miter"))


# columns, left to right
X_IN, W_IN = 0.05, 1.6
X_ENC, W_ENC = X_IN + W_IN + 0.35, 1.6
X_FR, W_FR = X_ENC + W_ENC + 0.45, 5.7
X_EX, W_EX = X_FR + W_FR + 0.45, 1.6
PAD, W_L, W_R = 0.2, 1.95, 2.7           # inside the loop frame: left and right column widths
Y_FR, H_FR, H_BOX, H_GAP = 0.1, 4.3, 1.45, 1.0
Y_MID = Y_FR + H_FR / 2

# the loop frame and its four steps
box(X_FR, Y_FR, W_FR, H_FR, "", fill="none", edge=MUTED, lw=2, ls=(0, (5, 4)))
xl, xr = X_FR + PAD, X_FR + W_FR - PAD - W_R
y_top, y_bot = Y_FR + H_FR - PAD - H_BOX, Y_FR + PAD
sample = box(xl, y_top, W_L, H_BOX, "Sample\n64 plans\n(2 steps)")
predict = box(xr, y_top, W_R, H_BOX, "1B predictor\nbatches of 16\n143 calls", fill=SLATE, color=WHITE)
score = box(xr, y_bot, W_R, H_BOX, "Distance\nto goal")
refit = box(xl, y_bot, W_L, H_BOX, "Refit to\nbest 16")
arrow((xl + W_L, sample[1]), (xr, predict[1]))
arrow((predict[0], y_top), (score[0], y_bot + H_BOX))
arrow((xr, score[1]), (xl + W_L, refit[1]))
arrow((refit[0], y_bot + H_BOX), (sample[0], y_top))
ax.text((refit[0] + predict[0]) / 2, Y_MID, "repeat 4×\n(then 2×)", ha="center", va="center", fontsize=FONT,
        linespacing=1.12)
ax.text(X_FR + W_FR, Y_FR + H_FR + 0.1, "calls per episode, N = 64", ha="right", va="bottom", fontsize=FONT, color=MUTED)

# inputs and encoder
H_IN = 1.1
frames = box(X_IN, Y_MID + 0.25, W_IN, H_IN, "Camera\nframes", fill="none", edge=MUTED, lw=2)
goal = box(X_IN, Y_MID - 0.25 - H_IN, W_IN, H_IN, "Goal\nimage", fill="none", edge=MUTED, lw=2)
# the encoder box spans both inputs, so their arrows run straight
enc = box(X_ENC, goal[1] - H_IN / 2, W_ENC, frames[1] - goal[1] + H_IN, "ViT-G\nencoder\n20 calls", fill=GREY)
arrow((X_IN + W_IN, frames[1]), (X_ENC, frames[1]))
arrow((X_IN + W_IN, goal[1]), (X_ENC, goal[1]))
arrow((X_ENC + W_ENC, Y_MID), (X_FR, Y_MID))

# output
box(X_EX, Y_MID - H_BOX / 2, W_EX, H_BOX, "Execute\nfirst\naction", fill="none", edge=MUTED, lw=2)
arrow((X_FR + W_FR, Y_MID), (X_EX, Y_MID))

fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf")
print(f"figure {W} x {H} in, type {FONT:.1f} pt")
