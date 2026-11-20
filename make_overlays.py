"""Overlay the generated values on Figure 6 of the article PDF.

Left: the figure as published. Right: the same figure with
  - a red ring around every plotted point that replay.py reproduces (F1-score and horizontal offset),
  - a black + at the generated position of the point (generated F1-score on the y axis, generated
    jitter offset on the x axis, converted with the grid-line and box-centre calibration of axes.csv),
  - a grey ring around every point that is not reproduced (there is none),
  - a label on each box with its stream positions and constants.
Writes overlays/figure_6_overlay.png and overlays/figure_6_zoom_numerical_branch.png.
Needs PyMuPDF, NumPy and matplotlib. Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26082319.pdf"
DOTS = HERE / "Sensors-2026-PMC13120463-10.3390--s26082319-ablation-f1-boxplot.csv"
OUT = HERE / "overlays"
ZOOM = 6          # render scale (pixels per pt)
TOL_F1, TOL_X = 1e-6, 1e-5   # the tolerances of replay.py
MEANS = [0.779, 0.790, 0.785, 0.742, 0.815]


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    axes = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
    g = [(float(a["pdf_coordinate_pt"]), float(a["label"])) for a in axes if a["axis"] == "y grid line"]
    b, a = np.polyfit([p[0] for p in g], [p[1] for p in g], 1)           # F1 = a + b * y_pt
    cx = np.array([float(r["pdf_coordinate_pt"]) for r in axes if r["axis"] == "box centre x"])
    pitch = (cx[-1] - cx[0]) / 4
    cmp_ = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
    pts = []
    for r, c in zip(csv.DictReader(open(DOTS, encoding="utf-8")), cmp_):
        k = int(r["stream_position"]) // 50
        gen_f, gen_x = float(c["F1-score_generated"]), float(c["x_offset_generated"])
        pts.append({"k": k, "x": float(r["x_pt"]), "y": float(r["y_pt"]),
                    "xg": cx[k] + pitch * gen_x, "yg": (gen_f - a) / b,
                    "ok": abs(float(c["F1-score_diff"])) <= TOL_F1 and abs(float(c["x_offset_diff"])) <= TOL_X,
                    "d": abs(float(c["F1-score_diff"]))})
    ok = [p for p in pts if p["ok"]]
    other = [p for p in pts if not p["ok"]]

    page = fitz.open(PDF)[20]
    clip = fitz.Rect(160, 272, 566, 521)
    img = render(page, clip)
    fig, axs = plt.subplots(1, 2, figsize=(18, 18 * clip.height / clip.width / 2 + 1.1), dpi=130)
    for ax in axs:
        ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axs[0].set_title("Figure 6 as published", fontsize=11)
    axs[1].set_title(f"Figure 6: {len(ok)} of {len(pts)} points reproduced by NumPy seed 42; "
                     "normal(mean, 0.01) and uniform(-0.1, 0.1) jitter", fontsize=10)
    ax = axs[1]
    ax.scatter([p["x"] for p in other], [p["y"] for p in other], s=34, facecolors="none", edgecolors="0.55", linewidths=0.8)
    ax.scatter([p["x"] for p in ok], [p["y"] for p in ok], s=38, facecolors="none", edgecolors="#d62728", linewidths=0.9)
    ax.scatter([p["xg"] for p in ok], [p["yg"] for p in ok], s=16, marker="+", color="black", linewidths=0.8)
    for k in range(5):
        top = min(p["y"] for p in pts if p["k"] == k)
        ax.annotate(f"draws {50 * k}-{50 * k + 49}\n{MEANS[k]} + 0.01 z", (cx[k], top - 5), ha="center", va="bottom",
                    fontsize=6, color="#d62728", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#d62728", lw=0.4, alpha=0.9))
    handles = [Line2D([], [], ls="", marker="o", mfc="none", mec="#d62728", label="published point, reproduced"),
               Line2D([], [], ls="", marker="+", color="black", label="generated value (F1-score and jitter)"),
               Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published point, not reproduced")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.text(0.5, 0.045, f"max |published - generated F1-score| in this figure: {max(p['d'] for p in pts):.1e}; "
             "the 250 jitter offsets are the 250 uniform draws that follow the normal draws", ha="center", fontsize=8, color="0.3")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.1, wspace=0.02)
    fig.savefig(OUT / "figure_6_overlay.png")
    plt.close(fig)

    k = 3                                   # close-up of one box: the crosses sit in the rings
    sel = [p for p in ok if p["k"] == k]
    zc = fitz.Rect(min(p["x"] for p in sel) - 6, min(p["y"] for p in sel) - 6,
                   max(p["x"] for p in sel) + 6, max(p["y"] for p in sel) + 6)
    zimg = render(page, zc)
    fz, az = plt.subplots(figsize=(4.2, 4.2 * zc.height / zc.width + 0.6), dpi=250)
    az.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    az.scatter([p["x"] for p in sel], [p["y"] for p in sel], s=70, facecolors="none", edgecolors="#d62728", linewidths=0.8)
    az.scatter([p["xg"] for p in sel], [p["yg"] for p in sel], s=40, marker="+", color="black", linewidths=0.8)
    az.set_xlim(zc.x0, zc.x1); az.set_ylim(zc.y1, zc.y0); az.axis("off")
    az.set_title("Figure 6, 'Numerical branch only' (close-up)\nred ring = published point, black + = 0.742 + 0.01 z[150:200], generated jitter",
                 fontsize=6)
    fz.tight_layout()
    fz.savefig(OUT / "figure_6_zoom_numerical_branch.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
