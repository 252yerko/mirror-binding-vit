"""figure5.py — Figure 5 of the paper: "left" against "upper" at epoch 40 for every ViT-Tiny trained
from scratch on ImageNet-100 (conditions 1, 2, 3 of osf.io/ducms; 6, 7 of osf.io/pxaz4; 8 of osf.io/dt938)
and the seven untrained networks (three random networks and the four epoch-0 checkpoints).
Far background, last layer after the final norm — the readout of the registered rules.
Only reads results/e_measure_full_c*_s*.csv; nothing is recomputed from the networks.
Checks the plotted means against Table 2 of the paper before saving.

  python figure5.py --res results --out figures/paper
"""
import argparse, csv, os
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="results")
ap.add_argument("--out", default="figures/paper")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

FILES = {1: "e_measure_full_c1_s{s}.csv", 2: "e_measure_full_c2_s{s}.csv", 3: "e_measure_full_c3_s{s}.csv",
         6: "e_measure_full_c67_c6_s{s}.csv", 7: "e_measure_full_c67_c7_s{s}.csv", 8: "e_measure_full_c8_s{s}.csv"}


def rows(c, s):
    return list(csv.DictReader(open(os.path.join(args.res, FILES[c].format(s=s)), encoding="utf-8")))


def point(c, s, name):
    r = [r for r in rows(c, s) if r["point"] == name]
    assert len(r) == 1, (c, s, name, len(r))
    return 100 * float(r[0]["left"]), 100 * float(r[0]["upper"])


P = {c: np.array([point(c, s, "ep40") for s in range(4)]) for c in FILES}
# untrained: three random networks (identical rows in every file; taken from condition 1, seed 0)
# and the epoch-0 checkpoints of seeds 0–3 (the conditions of a seed share their initialization)
rnd = {r["seed"]: (100 * float(r["left"]), 100 * float(r["upper"])) for r in rows(1, 0) if r["point"] == "random"}
for c in FILES:
    for s in range(4):
        other = {r["seed"]: (100 * float(r["left"]), 100 * float(r["upper"])) for r in rows(c, s) if r["point"] == "random"}
        assert other == rnd, f"random rows differ in condition {c}, seed {s}"
ep0 = [point(1, s, "ep00") for s in range(4)]
for c in (2, 3):
    assert [point(c, s, "ep00") for s in range(4)] == ep0, "epoch-0 checkpoints differ between conditions 1-3"
U = np.array(list(rnd.values()) + ep0)
assert len(U) == 7

# check against Table 2 of the paper (means of four seeds, rounded half up to 0.1 as in the table; untrained: ranges)
def r1(x):
    return float(Decimal(repr(round(float(x), 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


TABLE2 = {1: (52.3, 86.0), 2: (51.8, 86.0), 3: (51.1, 51.9), 6: (80.4, 77.8), 7: (51.0, 80.4), 8: (84.0, 51.7)}
for c, (l, u) in TABLE2.items():
    m = P[c].mean(0)
    assert (r1(m[0]), r1(m[1])) == (l, u), (c, m)
assert (r1(U[:, 0].min()), r1(U[:, 0].max())) == (50.2, 51.9), U[:, 0]
assert (r1(U[:, 1].min()), r1(U[:, 1].max())) == (49.3, 50.3), U[:, 1]
print("check against Table 2: ✅")

INK, INK2, GRAY = "#000000", "#444444", "#a8a7a1"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlelocation": "left", "axes.titleweight": "normal", "pdf.fonttype": 42})

# Okabe–Ito colours (safe for colour-vision deficiency); one colour and marker per condition
STY = {2: dict(c="#0072B2", m="o", fill=False),      # drawn first, so the filled condition-1 markers stay visible
       1: dict(c="#0072B2", m="o", fill=True),
       3: dict(c="#E69F00", m="s", fill=True),
       8: dict(c="#D55E00", m="D", fill=True),
       6: dict(c="#009E73", m="^", fill=True),
       7: dict(c="#CC79A7", m="v", fill=True)}
LABEL = {3: "3  vertical flips", 8: "8  photos rotated by 90°", 6: "6  ordered pair", 7: "7  unordered pair"}

fig, ax = plt.subplots(figsize=(3.6, 3.35))
ax.plot([44, 92], [44, 92], ls=(0, (4, 3)), lw=0.6, color=GRAY, zorder=0)
ax.axvline(50, ls=":", lw=0.6, color=GRAY, zorder=0)
ax.axhline(50, ls=":", lw=0.6, color=GRAY, zorder=0)
ax.text(87.0, 90.2, "no asymmetry", ha="right", va="center", fontsize=7, color=INK2)
ax.text(44.6, 50.4, "chance", fontsize=7, color=INK2, va="bottom")
ax.scatter(U[:, 0], U[:, 1], s=14, marker="x", color=GRAY, lw=0.8, zorder=2)
for c, st in STY.items():
    ax.scatter(P[c][:, 0], P[c][:, 1], s=18, marker=st["m"], lw=0.8, zorder=3,
               facecolors=st["c"] if st["fill"] else "white", edgecolors=st["c"])
# direct labels beside each group
m = {c: P[c].mean(0) for c in P}
ax.annotate("1  no flips (filled)\n2  horizontal flips (open)", (P[1][:, 0].max() + 1.8, m[1][1]), fontsize=7,
            color=STY[1]["c"], va="center")
ax.annotate(LABEL[7], (m[7][0] + 1.6, m[7][1]), fontsize=7, color=STY[7]["c"], va="center")
ax.annotate(LABEL[6], (m[6][0], m[6][1] - 3.2), fontsize=7, color=STY[6]["c"], ha="center", va="top")
ax.annotate(LABEL[8], (m[8][0], m[8][1] + 2.6), fontsize=7, color=STY[8]["c"], ha="center", va="bottom")
ax.annotate(LABEL[3], (m[3][0] + 5.5, m[3][1] + 0.4), fontsize=7, color=STY[3]["c"], va="center")
ax.annotate("untrained (7)", (U[:, 0].max() + 1.6, U[:, 1].min() - 0.8), fontsize=7, color=INK2, va="top")
ax.set_xlim(44, 92); ax.set_ylim(44, 92)
ax.set_xticks(range(50, 91, 10)); ax.set_yticks(range(50, 91, 10))
ax.set_aspect("equal")
ax.set_xlabel('“left” twin’s color decoded (%)')
ax.set_ylabel('“upper” twin’s color decoded (%)')
ax.set_title("The axis that is kept follows the training data and the task")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(args.out, f"figure5.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("→ figure5.png / figure5.pdf")
for c in (1, 2, 3, 6, 7, 8):
    print(f"  condition {c}: \"left\" {P[c][:,0].mean():.2f} [{P[c][:,0].min():.2f}, {P[c][:,0].max():.2f}], "
          f"\"upper\" {P[c][:,1].mean():.2f} [{P[c][:,1].min():.2f}, {P[c][:,1].max():.2f}]")
print(f"  untrained (7): \"left\" {U[:,0].min():.2f}–{U[:,0].max():.2f}, \"upper\" {U[:,1].min():.2f}–{U[:,1].max():.2f}")
