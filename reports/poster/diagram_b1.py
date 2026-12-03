"""Poster section B1 (speculative planning): draft and verify inside one planning iteration.

As in experiments/cascade_planner.py (cascade_cem) and the saved configuration of the benchmark's cascade
(outputs/e4/22m_1b_*/n0064/config.json: samples 64, cascade_draft 22m, rescore 16, elites 4):
  64 sampled plans -> the 22M draft scores all of them -> the draft's best 16 -> the 1B re-scores those 16 ->
  the 1B's best 4 refit the sampling distribution.
Calls per episode at N = 64 (handoff.md 4.2: 34 * ceil(candidates / 16) + 7): the 1B makes 41 in the cascade against
143 alone; the 22M draft makes 143. The narrowing is drawn: one mark per candidate, the ones that go on in the colour
of the model that chose them. Few words, large type: it is read from a poster. Coordinates are inches.
  python reports/poster/diagram_b1.py reports/poster/diagram_b1"""
import random
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, WHITE = "#1f1f1f", "#6b6b6b", "#ffffff"
SLATE, LIGHT, MAGENTA = "#39465a", "#dcdde0", "#ee7fac"   # the 1B, dropped candidates, the 22M draft
W, H = 11.85, 2.78
FONT = 22 * W / 11  # 22 pt at an 11 inch figure width
PITCH, MARK = 0.172, 0.13   # spacing and size of one candidate mark

out = sys.argv[1]
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, text, fill=LIGHT, color=INK):
    """A rounded box with its lower-left corner at (x, y)."""
    ax.add_patch(FancyBboxPatch((x + 0.08, y + 0.08), w - 0.16, h - 0.16, boxstyle="round,pad=0.08,rounding_size=0.12",
                                facecolor=fill, edgecolor="none", linewidth=0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FONT, color=color, linespacing=1.12)


def arrow(a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=26, linewidth=2.6, color=INK,
                                 shrinkA=0, shrinkB=0, capstyle="butt", joinstyle="miter"))


def grid(x, y_mid, side, kept, color):
    """side x side candidate marks with their left edge at x, centred on y_mid; the marks in `kept` take `color`,
    the others are faded. Returns the grid's width."""
    size = (side - 1) * PITCH + MARK
    for i in range(side * side):
        cx, cy = x + (i % side) * PITCH, y_mid + size / 2 - MARK - (i // side) * PITCH
        ax.add_patch(FancyBboxPatch((cx, cy), MARK, MARK, boxstyle="round,pad=0,rounding_size=0.025",
                                    facecolor=color if i in kept else LIGHT, edgecolor="none"))
    return size


def under(x_mid, text, color=INK):
    ax.text(x_mid, Y_LABEL, text, ha="center", va="top", fontsize=FONT, color=color)


rng = random.Random(3)
draft_best = set(rng.sample(range(64), 16))   # which 16 the draft keeps: scattered, the draft chooses by score
target_best = {1, 6, 8, 15}                    # which 4 of those 16 the 1B keeps (scattered, by hand)

GAP, H_BOX = 0.40, 1.42
PAD = 0.06                                    # clear space between a grid of marks and an arrow
Y_MID = 1.42
Y_LABEL = Y_MID - H_BOX / 2 - 0.12
W_DRAFT, W_TARGET, W_REFIT = 2.2, 2.75, 1.3

x = 0.12
g = grid(x, Y_MID, 8, set(range(64)), MUTED)                      # 64 sampled plans
under(x + g / 2, "64 plans")
arrow((x + g + PAD, Y_MID), (x + g + GAP, Y_MID)); x += g + GAP
box(x, Y_MID - H_BOX / 2, W_DRAFT, H_BOX, "22M draft\n143 calls", fill=MAGENTA)
arrow((x + W_DRAFT, Y_MID), (x + W_DRAFT + GAP - PAD, Y_MID)); x += W_DRAFT + GAP
g = grid(x, Y_MID, 8, draft_best, MAGENTA)                        # the draft's best 16 go on
under(x + g / 2, "best 16")
arrow((x + g + PAD, Y_MID), (x + g + GAP, Y_MID)); x += g + GAP
box(x, Y_MID - H_BOX / 2, W_TARGET, H_BOX, "1B predictor\n41 calls", fill=SLATE, color=WHITE)
under(x + W_TARGET / 2, "143 alone", MUTED)
x_target_right = x + W_TARGET
arrow((x + W_TARGET, Y_MID), (x + W_TARGET + GAP - PAD, Y_MID)); x += W_TARGET + GAP
g = grid(x, Y_MID, 4, target_best, SLATE)                         # of the 16 it scored, the 1B's best 4
under(x + g / 2, "best 4")
arrow((x + g + PAD, Y_MID), (x + g + GAP, Y_MID)); x += g + GAP
box(x, Y_MID - H_BOX / 2, W_REFIT, H_BOX, "Refit")
x_end = x + W_REFIT
ax.text(x_end, Y_MID + H_BOX / 2 + 0.12, "calls per episode, N = 64", ha="right", va="bottom", fontsize=FONT,
        color=MUTED)

fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf")
print(f"figure {W} x {H} in, type {FONT:.1f} pt; right edge of the last box at x = {x_end:.2f} of {W}; "
      f"1B box ends at {x_target_right:.2f}")
