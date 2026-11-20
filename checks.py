"""Consistency checks on the plotted points of Figure 6; no generator beyond NumPy's own.

Run:  python checks.py     (reads the CSV files written by extract_figure_points.py and replay.py)
"""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "Sensors-2026-PMC13120463-10.3390--s26082319-ablation-f1-boxplot.csv", encoding="utf-8")))
boxes = list(csv.DictReader(open(HERE / "boxes.csv", encoding="utf-8")))
axes = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
v = np.array([float(r["F1-score"]) for r in rows]).reshape(5, 50)
xo = np.array([float(r["x_offset"]) for r in rows]).reshape(5, 50)
names = [b["variant"] for b in boxes]
MEANS = np.array([0.779, 0.790, 0.785, 0.742, 0.815])       # Table 4, F1-Score
TABLE2_SD = {"Numerical branch only": 0.006, "Full model (proposed method)": 0.005}  # Table 2, F1-Score "mean ± SD"

print("1. What was read from the PDF")
g = [(float(a["pdf_coordinate_pt"]), float(a["label"])) for a in axes if a["axis"] == "y grid line"]
y, lab = np.array([p[0] for p in g]), np.array([p[1] for p in g])
b, a = np.polyfit(y, lab, 1)
print(f"   250 points in 5 boxes of 50; y calibration from {len(g)} grid lines ({0.02 / abs(b):.3f} pt per 0.02 F1), "
      f"largest residual {np.abs(a + b * y - lab).max():.1e} F1")
print(f"   1 F1 unit = {1 / abs(b):.2f} pt, so the fitted scale of 14.65 pt per draw is {14.65 / (1 / abs(b)):.4f} F1 units")

print("\n2. Least-squares fit of each box to its draws (unconstrained: F1 = a + b z)")
z = np.random.RandomState(42).standard_normal(250).reshape(5, 50)
for k in range(5):
    bb, aa = np.polyfit(z[k], v[k], 1)
    print(f"   {names[k]}: a = {aa:.6f}, b = {bb:.6f}  (Table 4 F1 {MEANS[k]}, sd 0.01)")

print("\n3. Control: the same recipe with other seeds")
hits = []
for seed in range(0, 2000):
    rs = np.random.RandomState(seed)
    f = np.concatenate([rs.normal(m, 0.01, 50) for m in MEANS])
    hits.append(int((np.abs(f - v.ravel()) <= 1e-6).sum()))
hits = np.array(hits)
print(f"   seeds 0-1999: points within 1e-6 of the recipe: seed 42 -> {hits[42]} of 250; "
      f"all other seeds: at most {np.delete(hits, 42).max()}")

print("\n4. The horizontal jitter is the next 250 draws of the same stream")
rs = np.random.RandomState(42)
for m in MEANS:
    rs.normal(m, 0.01, 50)
u = np.array([rs.uniform(-0.1, 0.1, 50) for _ in range(5)])
print(f"   largest |published offset - uniform(-0.1, 0.1) draw| = {np.abs(xo - u).max():.1e} box spacings; "
      f"published offsets lie in [{xo.min():.4f}, {xo.max():.4f}]")
rs = np.random.RandomState(42)
for m in MEANS:
    rs.normal(m, 0.01, 50)
rs.random_sample(7)
u2 = np.array([rs.uniform(-0.1, 0.1, 50) for _ in range(5)])
print(f"   after skipping 7 extra draws the offsets no longer match: largest difference {np.abs(xo - u2).max():.3f}")

print("\n5. Summaries of the plotted points against Table 4 and Table 2 (F1-Score)")
for k in range(5):
    print(f"   {names[k]}: Table 4 {MEANS[k]:.3f}; plotted mean {v[k].mean():.4f}, median {np.median(v[k]):.4f}, "
          f"SD {v[k].std(ddof=1):.4f}, range {v[k].min():.3f}-{v[k].max():.3f}")
for n_, s in TABLE2_SD.items():
    k = names.index(n_)
    print(f"   {n_}: Table 2 SD {s}; SD of the 50 plotted points {v[k].std(ddof=1):.4f} "
          f"({v[k].std(ddof=1) / s:.1f} times larger)")
print(f"   five-fold cross-validation gives 5 values per variant; the figure shows {v.shape[1]}")

print("\n6. Box shapes drawn in the PDF against the 50 plotted points of each box")
worst = 0
for k, bx in enumerate(boxes):
    q1, med, q3 = np.percentile(v[k], [25, 50, 75])
    iqr = q3 - q1
    lo = v[k][v[k] >= q1 - 1.5 * iqr].min()
    hi = v[k][v[k] <= q3 + 1.5 * iqr].max()
    pdf = [float(bx[c]) for c in ("median", "q1", "q3", "whisker_low", "whisker_high")]
    calc = [med, q1, q3, lo, hi]
    worst = max(worst, max(abs(p - c) for p, c in zip(pdf, calc)))
    print(f"   {names[k]}: median {pdf[0]:.4f} (points {med:.4f}), Q1 {pdf[1]:.4f} ({q1:.4f}), Q3 {pdf[2]:.4f} ({q3:.4f}), "
          f"whiskers {pdf[3]:.4f}-{pdf[4]:.4f} ({lo:.4f}-{hi:.4f})")
print(f"   largest difference between a drawn box element and the one computed from the points: {worst:.1e} F1")
print(f"   (box medians differ from Table 4 by {np.abs(np.array([float(b_['median']) for b_ in boxes]) - MEANS).max():.4f} at most)")
