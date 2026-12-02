import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# makes images/results.png and the two diagrams (pipeline.png, webcam_layout.png) for the README
# the numbers are copied from the output of face_recognition.py and open_set.py

surface = "#fcfcfb"; ink = "#0b0b0b"; ink2 = "#52514e"; grid = "#e4e3df"
blue = "#2a78d6"; orange = "#eb6834"; aqua = "#1baf7a"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": ink2,
                     "xtick.color": ink2, "ytick.color": ink2})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=surface)

# ---------- left: eigenfaces vs FaceNet (5-fold cross validation) ----------
names = ["Eigenfaces\n(no face crop)", "Eigenfaces\n(face crop)", "FaceNet\nembeddings"]
acc = [65.5, 68.4, 100]
bars = ax1.bar(names, acc, color=[blue, blue, orange], width=0.55)
for b, a in zip(bars, acc):
    ax1.text(b.get_x() + b.get_width()/2, a + 1.5, "%d%%" % round(a), ha="center", color=ink, fontweight="bold")
ax1.set_ylim(0, 112)
ax1.set_ylabel("accuracy (%)")
ax1.set_title("Cross validation accuracy, 9 people", loc="left", color=ink, fontweight="bold")

# ---------- right: threshold trade-off for "unknown" ----------
thr = [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0]
known = [75.3, 85.4, 92.4, 96.2, 98.7, 100, 100, 100]
lfw = [0, 0, 0, 0, 0, 0, 0, 1.5]
lookalike = [0, 0, 0, 0.3, 1.3, 9.6, 22.1, 61.4]
for y, c in [(known, blue), (lookalike, orange), (lfw, aqua)]:
    ax2.plot(thr, y, color=c, linewidth=2, marker="o", markersize=7, markeredgecolor=surface, markeredgewidth=2)
ax2.axvline(0.8, color=ink2, linewidth=1, linestyle=(0, (4, 3)))
ax2.text(0.795, 50, "threshold 0.8\n(the one I used)", ha="right", color=ink2, fontsize=9)
ax2.text(1.0, 94, "known people matched right", color=blue, ha="right", va="top", fontsize=9, fontweight="bold")
ax2.text(0.82, 72, "look-alike strangers\naccepted", color=orange, ha="left", va="bottom", fontsize=9, fontweight="bold")
ax2.text(0.605, 4, "LFW strangers\naccepted", color="#0f7a55", ha="left", va="bottom", fontsize=9, fontweight="bold")
ax2.set_ylim(-4, 108)
ax2.set_xlabel("distance threshold (smaller = stricter)")
ax2.set_ylabel("% of photos")
ax2.set_title("Choosing the threshold for \"unknown\" (Haar)", loc="left", color=ink, fontweight="bold")

for ax in (ax1, ax2):
    ax.set_facecolor(surface)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

fig.tight_layout()
fig.savefig("images/results.png", dpi=150, facecolor=surface)
print("saved images/results.png")


# ======================================================================
# diagrams (no real faces in them)
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

def box(ax, x, y, w, h, text, color, tcolor="white", size=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=color, edgecolor="none"))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", color=tcolor, fontsize=size, fontweight="bold")

def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=ink2, linewidth=1.4))

# ---------- pipeline ----------
fig, ax = plt.subplots(figsize=(12.6, 4.6), facecolor=surface)
ax.set_xlim(-0.05, 12.65); ax.set_ylim(0, 4.6); ax.axis("off")
ax.text(0, 4.35, "1. Eigenfaces, built from scratch (9 fixed people)", fontsize=11, fontweight="bold", color="#0b0b0b")
steps = ["Photo", "Find the\nface (Haar)", "Grayscale\n300x300", "PCA\n150 eigenfaces", "LDA", "MLP\n10 + 10", "One of the\n9 names"]
w, g = 1.5, 0.35
for i, t in enumerate(steps):
    x = i * (w + g)
    box(ax, x, 2.95, w, 0.9, t, blue)
    if i > 0:
        arrow(ax, x - g + 0.03, 3.4, x - 0.03, 3.4)

ax.text(0, 2.35, "2. FaceNet and the open set (anyone can be added, no training)", fontsize=11, fontweight="bold", color="#0b0b0b")
steps2 = ["Photo", "Find the face\n(Haar or MTCNN)", "FaceNet\n512 numbers", "Closest saved\nperson (distance)", "Distance under\nthe threshold?"]
w2 = 2.0; g2 = (12.6 - 5 * w2) / 4
for i, t in enumerate(steps2):
    x = i * (w2 + g2)
    box(ax, x, 0.95, w2, 0.9, t, orange)
    if i > 0:
        arrow(ax, x - g2 + 0.03, 1.4, x - 0.03, 1.4)
x_last = 4 * (w2 + g2)
box(ax, x_last - 0.95, 0.0, 1.3, 0.55, "yes: the name", aqua, size=8.5)
box(ax, x_last + 0.55, 0.0, 1.3, 0.55, "no: Unknown", "#8a8a85", size=8.5)
arrow(ax, x_last + 0.3, 0.95, x_last - 0.2, 0.6)
arrow(ax, x_last + 1.6, 0.95, x_last + 1.2, 0.6)
fig.savefig("images/pipeline.png", dpi=150, facecolor=surface, bbox_inches="tight")
plt.close(fig)

# ---------- webcam window ----------
def webcam_panel(ax, title, mode):
    ax.set_xlim(0, 6.4); ax.set_ylim(0, 4.8); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color="#0b0b0b")
    ax.add_patch(Rectangle((0, 0), 6.4, 4.8, facecolor="#33332f", edgecolor="#0b0b0b", linewidth=2))
    if mode == "live":
        box(ax, 0.1, 4.25, 1.8, 0.45, "Add person", "#005aa0", size=8.5)
        box(ax, 2.0, 4.25, 0.9, 0.45, "Quit", "#464646", size=8.5)
        ax.add_patch(Rectangle((0.7, 1.0), 2.0, 2.4, fill=False, edgecolor="#00c800", linewidth=2.5))
        ax.text(0.7, 3.5, "Name (0.34)", color="#00c800", fontsize=9, fontweight="bold")
        ax.text(1.7, 2.2, "known\nperson", color="#7d7d78", ha="center", va="center", fontsize=9)
        ax.add_patch(Rectangle((3.7, 1.0), 2.0, 2.4, fill=False, edgecolor="#ff2a2a", linewidth=2.5))
        ax.text(3.7, 3.5, "Unknown (1.10)", color="#ff2a2a", fontsize=9, fontweight="bold")
        ax.text(4.7, 2.2, "stranger", color="#7d7d78", ha="center", va="center", fontsize=9)
        ax.text(0.1, 0.2, "Red box = unknown person. Click Add person to save them.", color="white", fontsize=7.5)
    else:
        box(ax, 0.1, 4.25, 1.0, 0.45, "Save", "#008200", size=8.5)
        box(ax, 1.2, 4.25, 1.2, 0.45, "Cancel", "#464646", size=8.5)
        ax.text(0.1, 3.85, "Type a name: Sam_", color="white", fontsize=9, fontweight="bold")
        ax.text(0.1, 3.55, "Only add people who agree to it", color="white", fontsize=7.5)
        ax.add_patch(Rectangle((2.2, 0.7), 2.0, 2.1, fill=False, edgecolor="#ff2a2a", linewidth=2.5))
        ax.text(2.2, 2.9, "Unknown (1.10)", color="#ff2a2a", fontsize=9, fontweight="bold", va="bottom")
        ax.text(3.2, 1.75, "person to add", color="#7d7d78", ha="center", va="center", fontsize=9)
        ax.text(0.1, 0.2, "after Save: 5 frames are captured (Saving 3/5)", color="white", fontsize=7.5)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.3), facecolor=surface)
webcam_panel(a1, "Normal view", "live")
webcam_panel(a2, "After clicking Add person", "naming")
fig.text(0.5, 0.01, "Schematic of the webcam window (boxes and buttons are drawn like the real ones, no real faces are shown)", ha="center", color=ink2, fontsize=8.5)
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
fig.savefig("images/webcam_layout.png", dpi=150, facecolor=surface)
plt.close(fig)
print("saved images/pipeline.png and images/webcam_layout.png")
