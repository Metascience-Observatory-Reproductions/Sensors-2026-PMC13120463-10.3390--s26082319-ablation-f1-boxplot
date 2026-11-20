"""Regenerate the points plotted in Figure 6 of the article with NumPy only.

The recipe (one program, one seed, drawn in this order):

    np.random.seed(42)
    for each of the five model variants:  F1 = np.random.normal(mean, 0.01, 50)
    for each of the five model variants:  jitter = np.random.uniform(-0.1, 0.1, 50)

`mean` is the F1-score printed for the variant in Table 4. The jitter is the horizontal offset of
a point from the centre of its box, in box spacings (the default jitter of a seaborn strip plot).

Reads the plotted points transcribed from the PDF by extract_figure_points.py, writes
compare.csv (published, generated, diff) and exits non-zero unless every point matches within
the tolerances below.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Sensors-2026-PMC13120463-10.3390--s26082319-ablation-f1-boxplot.csv"
TOL_F1 = 1e-6        # F1 units; 0.0015 pt on the page, about 50x the float32 precision of the PDF coordinates
TOL_X = 1e-5         # box spacings; 0.0007 pt on the page

MEANS = [0.779, 0.790, 0.785, 0.742, 0.815]   # Table 4, F1-Score column, in the order of the boxes
SD = 0.01

np.random.seed(42)
f1 = np.concatenate([np.random.normal(m, SD, 50) for m in MEANS])
jitter = np.concatenate([np.random.uniform(-0.1, 0.1, 50) for _ in MEANS])

rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
assert len(rows) == 250
out, bad = [], 0
for r in rows:
    i = int(r["stream_position"])
    pub_f, pub_x = float(r["F1-score"]), float(r["x_offset"])
    d_f, d_x = pub_f - f1[i], pub_x - jitter[i]
    bad += (abs(d_f) > TOL_F1) + (abs(d_x) > TOL_X)
    out.append({"variant": r["variant"], "dot": r["dot"], "stream_position": i,
                "F1-score_published": repr(pub_f), "F1-score_generated": repr(float(f1[i])),
                "F1-score_diff": "0" if d_f == 0 else f"{d_f:.2e}",
                "x_offset_published": repr(pub_x), "x_offset_generated": repr(float(jitter[i])),
                "x_offset_diff": "0" if d_x == 0 else f"{d_x:.2e}"})
with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

for k, m in enumerate(MEANS):
    sub = out[50 * k:50 * k + 50]
    mf = max(abs(float(s["F1-score_diff"])) for s in sub)
    mx = max(abs(float(s["x_offset_diff"])) for s in sub)
    print(f"{rows[50 * k]['variant']}: mean {m}, 50 F1-scores (largest |diff| {mf:.1e}) and 50 offsets (largest |diff| {mx:.1e})")
n = 2 * len(rows)
print(f"\n{n - bad} of {n} plotted values reproduced (250 F1-scores within {TOL_F1:g}, 250 horizontal offsets within {TOL_X:g} box spacings).")
sys.exit(0 if bad == 0 else 1)
