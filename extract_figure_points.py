"""Read the plotted points of Figure 6 (page 21) out of the article PDF.

Needs PyMuPDF and the article PDF saved as sources/10.3390--s26082319.pdf (open access, not
redistributed with this repository). Writes

  Sensors-2026-PMC13120463-10.3390--s26082319-ablation-f1-boxplot.csv
      one row per plotted point, in the order the PDF draws them: variant, dot, stream_position
      (0-249, the drawing order), PDF x and y coordinates (pt), the F1-score read off the y axis
      and x_offset (horizontal distance from the centre of the point's box, in box spacings)
  axes.csv
      the six y-axis grid lines (PDF y coordinate and printed label) and the five box centres
  boxes.csv
      the box-plot shapes drawn by the PDF (median, quartiles, whisker ends) in F1-score units

How it works: every point is a filled circle (eight Bezier curves, 2.8 pt wide); its centre is the
centre of its bounding box. The y axis is calibrated by least squares from the six grid lines and
their printed labels (0.74 ... 0.84). The box centres are the midpoints of the five median lines.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26082319.pdf"
OUT = HERE / "Sensors-2026-PMC13120463-10.3390--s26082319-ablation-f1-boxplot.csv"
PAGE = 21
VARIANTS = ["w/o Cross-modal temporal alignment", "w/o Multilingual semantic denoising",
            "w/o Semantic-numerical collaborative fusion", "Numerical branch only",
            "Full model (proposed method)"]


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    draw = page.get_drawings()
    dots, grid, medians, boxes = [], [], [], []
    for order, d in enumerate(draw):
        r, ops = d["rect"], [it[0] for it in d["items"]]
        if d["type"] == "f" and ops == ["c"] * 8 and abs(r.width - 2.8) < 0.1:
            dots.append({"order": order, "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2, "fill": tuple(d["fill"])})
        elif d["type"] == "s" and ops == ["l"] and r.height == 0 and abs(r.width - 360.298) < 0.1 \
                and abs(d["width"] - 0.30888) < 1e-4:
            grid.append(r.y0)                              # horizontal grid lines
        elif d["type"] == "s" and ops == ["l"] and r.height == 0 and abs(r.width - 43.236) < 0.1:
            medians.append(((r.x0 + r.x1) / 2, r.y0))      # median line of a box
        elif d["type"] == "f" and ops == ["l"] * 4 and abs(r.width - 43.236) < 0.1:
            boxes.append(r)                                # filled box (Q1 to Q3)
    assert len(dots) == 250 and len(grid) == 6 and len(medians) == 5 and len(boxes) == 5, \
        (len(dots), len(grid), len(medians), len(boxes))
    grid.sort()
    words = page.get_text("words")
    labels = []
    for y in grid:
        w = [w for w in words if abs((w[1] + w[3]) / 2 - y) < 3 and 175 < w[0] < 196 and re.fullmatch(r"0\.\d\d", w[4])]
        labels.append(float(w[0][4]))
    b, a = np.polyfit(grid, labels, 1)                     # F1 = a + b * y_pt
    resid = np.abs(a + b * np.array(grid) - labels).max()
    medians.sort()
    cx = np.array([m[0] for m in medians])
    pitch = (cx[-1] - cx[0]) / 4
    print(f"y axis: F1-score = {a:.6f} + {b:.9f} * y_pt from {len(grid)} grid lines, largest residual {resid:.2e}")
    print(f"box centres x = {', '.join(f'{c:.3f}' for c in cx)} pt; spacing {pitch:.4f} pt "
          f"(largest deviation from equal spacing {np.abs(cx - (cx[0] + pitch * np.arange(5))).max():.1e} pt)")
    # which variant: dots are drawn variant by variant; the five colour groups are ordered by x
    rows = []
    for k in range(5):
        grp = sorted(dots[50 * k:50 * k + 50], key=lambda d: d["order"])
        assert len({d["fill"] for d in grp}) == 1, "a block of 50 dots must share one colour"
        assert abs(np.mean([d["x"] for d in grp]) - cx[k]) < 10, "block k must sit on box k"
        for i, d in enumerate(grp, 1):
            rows.append({"variant": VARIANTS[k], "dot": i, "stream_position": 50 * k + i - 1,
                         "x_pt": f"{d['x']:.4f}", "y_pt": f"{d['y']:.4f}", "F1-score": repr(float(a + b * d["y"])),
                         "x_offset": repr(float((d["x"] - cx[k]) / pitch))})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(HERE / "axes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["axis", "pdf_coordinate_pt", "label"])
        for y, lab in zip(grid, labels):
            w.writerow(["y grid line", f"{y:.4f}", f"{lab:.2f}"])
        for k, c in enumerate(cx):
            w.writerow(["box centre x", f"{c:.4f}", VARIANTS[k]])
    meds = sorted(medians)
    boxes.sort(key=lambda r: r.x0)
    caps = {}                                              # whisker caps: 21.6 pt wide horizontal lines
    for d in draw:
        r = d["rect"]
        if d["type"] == "s" and [it[0] for it in d["items"]] == ["l"] and r.height == 0 and abs(r.width - 21.618) < 0.1:
            caps.setdefault(int(np.argmin(np.abs(cx - (r.x0 + r.x1) / 2))), []).append(r.y0)
    with open(HERE / "boxes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "median", "q1", "q3", "whisker_low", "whisker_high"])
        for k in range(5):
            f1 = lambda y: repr(float(a + b * y))
            w.writerow([VARIANTS[k], f1(meds[k][1]), f1(boxes[k].y1), f1(boxes[k].y0),
                        f1(max(caps[k])), f1(min(caps[k]))])
    print(f"wrote {OUT.name}: {len(rows)} points in 5 boxes of 50; wrote axes.csv, boxes.csv")


if __name__ == "__main__":
    main()
