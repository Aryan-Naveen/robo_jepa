"""Poster section A1: one predictor block, the linear layers W8A8 quantizes, and where the two kinds of fix apply.

Structure as in app/robo_jepa/robo_jepa/models/utils/modules.py (Block, RoPEAttention, MLP) for the released 1B
(models/wm-scaling-1b-norms/config.json: RMSNorm, per-head q/k RMSNorm, GELU MLP, 40 blocks):
  attention   norm1 -> q and kv linears -> per-head q/k norm, RoPE -> attention kernel -> proj linear -> residual add
  MLP         norm2 -> fc1 -> GELU -> fc2 -> residual add
Colours follow plot 2: linear layers blue (what W8A8 runs in 8-bit), attention kernel aqua (what SageAttention
replaces), everything else grey (untouched). Markers sit on the input of a quantized linear (experiments/quarot.py,
experiments/smoothquant.py):
  offline  folded into the weights once: the inputs of q/kv and fc1 (they read the residual stream) and of proj
  online   a step run on every call where nothing can be folded: the input of fc2, behind the GELU; QuaRot also
           mixes across heads at proj's input
The colour key (8-bit linear layers, SageAttention) sits beside the marker legend.
Few words, large type: it is read from a poster. Coordinates are inches.
  python reports/poster/diagram_a1.py reports/poster/diagram_a1"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

INK, MUTED, WHITE = "#1f1f1f", "#6b6b6b", "#ffffff"
BLUE, AQUA, GREY, LIGHT = "#257de0", "#00b894", "#b9bcc2", "#dcdde0"
SLATE, YELLOW = "#39465a", "#f2a600"       # the two markers: offline, online
W, H = 11.6, 5.7
FONT = 22 * W / 11  # 22 pt at an 11 inch figure width
LW = 2.6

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
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=24, linewidth=LW, color=INK,
                                 shrinkA=0, shrinkB=0, capstyle="butt", joinstyle="miter"))


def line(points):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=INK, linewidth=LW, solid_capstyle="butt", solid_joinstyle="miter")


def offline(x, y, r=0.15):
    ax.add_patch(Circle((x, y), r, facecolor=SLATE, edgecolor=WHITE, linewidth=2, zorder=5))


def online(x, y, r=0.18):
    ax.add_patch(Polygon([(x - r, y), (x, y + r), (x + r, y), (x, y - r)], closed=True, facecolor=YELLOW,
                         edgecolor=INK, linewidth=1.6, zorder=5))


def plus(x, y, r=0.27):
    ax.add_patch(Circle((x, y), r, facecolor=WHITE, edgecolor=INK, linewidth=LW, zorder=4))
    ax.text(x, y, "+", ha="center", va="center", fontsize=FONT, zorder=5)
    return r


def row(y, h, boxes, gaps, x0, skip_y):
    """One sub-layer: boxes left to right from x0 with the given gaps, then the residual add; the residual stream
    branches before the first box, runs along skip_y and rejoins at the add. Returns ([left, right] per box, add x)."""
    x, spans = x0, []
    for (text, w, fill, color), gap in zip(boxes, gaps):
        box(x, y, w, h, text, fill, color)
        spans.append((x, x + w))
        x += w + gap
    mid, r = y + h / 2, 0.27
    xp = x + r
    plus(xp, mid)
    for (_, right), (left, _) in zip(spans[:-1], spans[1:]):
        arrow((right, mid), (left, mid))
    arrow((spans[-1][1], mid), (xp - r, mid))
    xb = x0 - 0.3                                           # where the residual stream branches
    line([(xb, mid), (xb, skip_y), (xp, skip_y)])
    arrow((xp, skip_y), (xp, mid + (r if skip_y > mid else -r)))
    arrow((xb, mid), (spans[0][0], mid))
    return spans, xp


X0 = 0.6
H1, H2 = 1.5, 1.1
Y1 = H - 0.55 - H1                 # attention row; its residual line runs above it
Y2 = Y1 - 0.75 - H2                # MLP row; its residual line runs below it
attn = [("Norm", 1.12, GREY, INK), ("Query,\nkey/value\nlinears", 1.9, BLUE, WHITE), ("Norm,\nRoPE", 1.22, LIGHT, INK),
        ("Attention\nkernel", 1.9, AQUA, INK), ("Output\nlinear", 1.45, BLUE, WHITE)]
a_spans, xp = row(Y1, H1, attn, [0.58, 0.3, 0.3, 0.9, 0.32], X0, Y1 + H1 + 0.3)
m1 = Y1 + H1 / 2
def tlabel(x, y, i, dy):
    """Name of the transform at a marker (T1..T4, as in the poster's equations), above or below it."""
    ax.text(x, y + dy, f"$T_{i}$", ha="center", va="center", fontsize=FONT * 1.05)


x_t1 = (a_spans[0][1] + a_spans[1][0]) / 2 - 0.08
offline(x_t1, m1); tlabel(x_t1, m1, 1, 0.45)                                  # input of q and kv (residual stream)
offline(a_spans[3][1] + 0.2, m1); tlabel(a_spans[3][1] + 0.2, m1, 2, 0.45)    # input of proj (values)
online(a_spans[3][1] + 0.53, m1); tlabel(a_spans[3][1] + 0.58, m1, 3, -0.45)  # the head mix, same input (Hadamard only)

# the MLP row uses the same left edge and ends at the same add position
mlp_w = [1.12, 1.9, 1.22, 1.9]
free = (xp - 0.27) - X0 - sum(mlp_w)
gaps = [0.58, 0.3, 0.75, free - 0.58 - 0.3 - 0.75]
mlp = [("Norm", mlp_w[0], GREY, INK), ("Linear 1", mlp_w[1], BLUE, WHITE), ("GELU", mlp_w[2], LIGHT, INK),
       ("Linear 2", mlp_w[3], BLUE, WHITE)]
m_spans, xp2 = row(Y2, H2, mlp, gaps, X0, Y2 - 0.3)
m2 = Y2 + H2 / 2
x_m1, x_m4 = (m_spans[0][1] + m_spans[1][0]) / 2 - 0.08, (m_spans[2][1] + m_spans[3][0]) / 2 - 0.1
offline(x_m1, m2); tlabel(x_m1, m2, 1, 0.38)                                  # input of fc1 (residual stream)
online(x_m4, m2); tlabel(x_m4, m2, 4, 0.4)                                    # input of fc2, behind the GELU

# the stream: in from the left, attention row, wrap to the MLP row, out on the right
xb, xr, y_wrap = X0 - 0.3, xp + 0.27 + 0.22, (Y1 + Y2 + H2) / 2
line([(0.05, m1), (xb, m1)])
line([(xp + 0.27, m1), (xr, m1), (xr, y_wrap), (0.1, y_wrap), (0.1, m2), (xb, m2)])
arrow((xp2 + 0.27, m2), (xp2 + 0.27 + 0.4, m2))

# legend
yl = Y2 - 0.3 - 0.55
offline(0.4, yl); ax.text(0.75, yl, "offline: $T$ folded into the weights", ha="left", va="center", fontsize=FONT)
online(0.4, yl - 0.5); ax.text(0.75, yl - 0.5, "online: $T$ applied on every call", ha="left", va="center", fontsize=FONT)
# colour key, to the right of the marker legend
for y, fill, text in ((yl, BLUE, "8-bit linear layers"), (yl - 0.5, AQUA, "SageAttention")):
    ax.add_patch(FancyBboxPatch((6.82, y - 0.13), 0.26, 0.26, boxstyle="round,pad=0.03,rounding_size=0.06",
                                facecolor=fill, edgecolor="none"))
    ax.text(7.3, y, text, ha="left", va="center", fontsize=FONT)

fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf")
print(f"figure {W} x {H} in, type {FONT:.1f} pt; attention row ends at x = {xp + 0.27:.2f}, legend bottom at y = {yl - 0.7:.2f}")
