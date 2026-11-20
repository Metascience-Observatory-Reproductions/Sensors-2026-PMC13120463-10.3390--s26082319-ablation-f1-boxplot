# Reproducing data in "A Cross-Modal Temporal Alignment Framework for Artificial Intelligence-Driven Sensing in Multilingual Risk Monitoring" with a random number generator

**Summary**

- All 250 points plotted in Figure 6 (box plot of F1-scores, 50 points for each of 5 model variants) are reproduced, both their F1-score and their horizontal position: 500 of 500 plotted values.
- The recipe is NumPy `np.random.seed(42)`, then `np.random.normal(mean, 0.01, 50)` for each variant, then `np.random.uniform(-0.1, 0.1, 50)` for each variant. Each `mean` is the F1-Score the paper prints for that variant in Table 4.
- The paper presents the figure as "Box plot of F1-score distribution in module ablation experiments." It does not mention simulation, a random seed, or 50 repetitions.
- The paper's other statistics do not agree with the plotted points: Table 2 gives F1 standard deviations of 0.005-0.006 from five-fold cross-validation, the plotted points have 0.009-0.011 and there are 50 of them per variant.

## Paper

Hanzhi Sun, Jiarui Zhang, Wei Hong, Yihan Fang, Mengqi Ma, Kehan Shi, Manzhou Li. "A Cross-Modal Temporal Alignment Framework for Artificial Intelligence-Driven Sensing in Multilingual Risk Monitoring". *Sensors (Basel, Switzerland)* 2026, 26(8), 2319. DOI: [10.3390/s26082319](https://doi.org/10.3390/s26082319). Europe PMC: [PMC13120463](https://europepmc.org/article/PMC/PMC13120463).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 6 (page 21 of the article PDF) is a vector graphic: a box plot with one strip of 50 dots per model variant. The caption reads: "Box plot of F1-score distribution in module ablation experiments. The results highlight the independent and synergistic contributions of each core component. The full model consistently achieves the highest median F1-score". Section 4.4 (Module Ablation Study) begins "As shown in Table 4 and Figure 6, the numerical-only variant performs substantially worse than the full model across all metrics".

Table 4 ("Module ablation results.") lists one F1-Score per variant: 0.779, 0.790, 0.785, 0.742, 0.815. Table 2's caption says "Results are presented as mean ± standard deviation across five-fold cross-validation." Section 4.1.1 says "five-fold cross-validation was introduced during training". The Data Availability Statement says "The source code, data preprocessing pipelines, and anonymized feature-level datasets presented in this study will be made publicly available upon the acceptance of the manuscript". The paper gives no seed and no number of repetitions, and no sentence says where the 50 values per variant come from. Section 4.1.1 names "Python 3.10 environment using scientific computing libraries including NumPy 1.24, Pandas 1.5, and Scikit-learn 1.2".

`extract_figure_points.py` reads the 250 dots from the PDF (centre of each filled circle, F1 value from the six grid lines and their labels, residual 2.7e-08 F1) into `Sensors-2026-PMC13120463-10.3390--s26082319-ablation-f1-boxplot.csv`, in the order the PDF draws them.

## Finding

```python
import numpy as np

np.random.seed(42)

# F1-Score column of Table 4, in the order of the boxes of Figure 6
variants = [("w/o Cross-modal temporal alignment", 0.779),
            ("w/o Multilingual semantic denoising", 0.790),
            ("w/o Semantic-numerical collaborative fusion", 0.785),
            ("Numerical branch only", 0.742),
            ("Full model (proposed method)", 0.815)]

# 1. the 250 plotted F1-scores: 50 normal draws per variant, standard deviation 0.01
f1 = {name: np.random.normal(mean, 0.01, 50) for name, mean in variants}

# 2. the horizontal position of each point: offset from the centre of its box, in box
#    spacings, 50 uniform draws per variant, drawn after all the normal draws
jitter = {name: np.random.uniform(-0.1, 0.1, 50) for name, _ in variants}

for name, mean in variants:
    print(f"{name}: first F1-score {f1[name][0]:.6f}, first offset {jitter[name][0]:+.6f}")
```

- **Y axis.** The five boxes are `mean + 0.01 z` with `z` the standard normal draws 0-49, 50-99, 100-149, 150-199 and 200-249 of seed 42. A least-squares fit of each box to its draws gives a = mean and b = 0.01 to six decimals (`checks.py`, 2). The scale of 0.01 is 14.65 pt on the page, the figure the screen found.
- **X axis.** The horizontal offsets of the dots from their box centre are the 250 uniform draws that follow the normal draws in the same stream, uniform on (-0.1, 0.1).
- **Derived values.** The box medians, quartiles and whiskers drawn in the PDF equal those computed from the 250 plotted points, within 5.2e-08 F1 (`checks.py`, 6): the box plot was drawn from these 250 points. No rounded value is involved: the points are not rounded to the three decimals of the tables.
- **Not stated by the paper.** The paper does not say that the values were simulated, and Table 4's F1 values are the `mean` parameters of the five normal distributions.
- Run `python replay.py`; it prints `500 of 500 plotted values reproduced (250 F1-scores within 1e-06, 250 horizontal offsets within 1e-05 box spacings).` and writes `compare.csv`.

## Published vs generated values

First and last two points of each box; `compare.csv` has all 250. "Published" is the value read from the PDF.

<table>
<tr><th rowspan="2">point</th><th colspan="2">F1-score (y axis)</th><th colspan="2">x offset (box spacings)</th><th rowspan="2">F1 diff</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td colspan="6"><b>w/o Cross-modal temporal alignment</b>: <code>np.random.normal(0.779, 0.01, 50)</code>, stream positions 0-49</td></tr>
<tr><td>1</td><td>0.783967</td><td>0.783967</td><td>0.032039</td><td>0.032039</td><td>4.64e-09</td></tr>
<tr><td>2</td><td>0.777617</td><td>0.777617</td><td>-0.044013</td><td>-0.044013</td><td>5.48e-09</td></tr>
<tr><td>49</td><td>0.782436</td><td>0.782436</td><td>-0.079844</td><td>-0.079844</td><td>-1.56e-08</td></tr>
<tr><td>50</td><td>0.761370</td><td>0.761370</td><td>-0.096355</td><td>-0.096356</td><td>-1.40e-08</td></tr>
<tr><td colspan="6"><b>w/o Multilingual semantic denoising</b>: <code>np.random.normal(0.79, 0.01, 50)</code>, stream positions 50-99</td></tr>
<tr><td>1</td><td>0.793241</td><td>0.793241</td><td>-0.081111</td><td>-0.081111</td><td>-1.84e-08</td></tr>
<tr><td>2</td><td>0.786149</td><td>0.786149</td><td>0.036601</td><td>0.036601</td><td>-2.78e-08</td></tr>
<tr><td>49</td><td>0.790051</td><td>0.790051</td><td>0.058315</td><td>0.058316</td><td>3.62e-08</td></tr>
<tr><td>50</td><td>0.787654</td><td>0.787654</td><td>0.057923</td><td>0.057924</td><td>4.45e-08</td></tr>
<tr><td colspan="6"><b>w/o Semantic-numerical collaborative fusion</b>: <code>np.random.normal(0.785, 0.01, 50)</code>, stream positions 100-149</td></tr>
<tr><td>1</td><td>0.770846</td><td>0.770846</td><td>-0.081759</td><td>-0.081759</td><td>4.52e-09</td></tr>
<tr><td>2</td><td>0.780794</td><td>0.780794</td><td>-0.001116</td><td>-0.001116</td><td>9.47e-09</td></tr>
<tr><td>49</td><td>0.790219</td><td>0.790219</td><td>-0.097569</td><td>-0.097569</td><td>-1.55e-08</td></tr>
<tr><td>50</td><td>0.787970</td><td>0.787970</td><td>0.093976</td><td>0.093976</td><td>-2.48e-08</td></tr>
<tr><td colspan="6"><b>Numerical branch only</b>: <code>np.random.normal(0.742, 0.01, 50)</code>, stream positions 150-199</td></tr>
<tr><td>1</td><td>0.744505</td><td>0.744505</td><td>-0.091368</td><td>-0.091368</td><td>-4.84e-09</td></tr>
<tr><td>2</td><td>0.745464</td><td>0.745464</td><td>0.078229</td><td>0.078229</td><td>-9.45e-09</td></tr>
<tr><td>49</td><td>0.742582</td><td>0.742582</td><td>0.018826</td><td>0.018826</td><td>-1.10e-08</td></tr>
<tr><td>50</td><td>0.730570</td><td>0.730570</td><td>-0.023821</td><td>-0.023822</td><td>-1.85e-08</td></tr>
<tr><td colspan="6"><b>Full model (proposed method)</b>: <code>np.random.normal(0.815, 0.01, 50)</code>, stream positions 200-249</td></tr>
<tr><td>1</td><td>0.818578</td><td>0.818578</td><td>0.093982</td><td>0.093983</td><td>6.77e-09</td></tr>
<tr><td>2</td><td>0.820608</td><td>0.820608</td><td>0.068423</td><td>0.068424</td><td>1.53e-08</td></tr>
<tr><td>49</td><td>0.832655</td><td>0.832655</td><td>0.002798</td><td>0.002798</td><td>2.81e-08</td></tr>
<tr><td>50</td><td>0.819050</td><td>0.819050</td><td>0.056731</td><td>0.056731</td><td>2.62e-08</td></tr>
</table>

## Figure overlays

Red ring: published point the generator reproduces; black `+`: the generated value (F1-score and jitter); grey ring: not reproduced (none).

![Figure 6: 250 of 250 points reproduced](overlays/figure_6_overlay.png)

Figure 6 of Sun et al. 2026 (CC BY 4.0), with markers added.

![Figure 6, Numerical branch only: 50 of 50 points reproduced](overlays/figure_6_zoom_numerical_branch.png)

Close-up of one box, from Figure 6 of Sun et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. The six grid lines fit the labels 0.74-0.84 with residual 2.7e-08 F1; one F1 unit is 1465.02 pt.
2. Unconstrained fits of the five boxes give `F1 = mean + 0.010000 z` for each Table 4 mean.
3. Control: the same recipe with seeds 0-1999 puts at most 2 of the 250 points within 1e-06; seed 42 puts 250.
4. The jitter matches the draws that follow the normal draws directly (largest difference 1.3e-06 box spacings). Skipping 7 draws first gives differences up to 0.189.
5. Plotted means: 0.7767, 0.7902, 0.7846, 0.7428, 0.8165, against Table 4's 0.779, 0.790, 0.785, 0.742, 0.815 (at most 0.0023 apart). Plotted SDs: 0.0093, 0.0087, 0.0102, 0.0089, 0.0109.
6. Table 2 (F1-Score, "mean ± standard deviation across five-fold cross-validation") gives SD 0.006 for "Transformer (numerical only)" and 0.005 for "Proposed method"; the 50 plotted points of "Numerical branch only" and "Full model" have SD 0.0089 and 0.0109 (1.5 and 2.2 times larger). Five-fold cross-validation gives 5 values per variant; the figure shows 50.

## Not explained

- How the paper's 50 values per variant were obtained, and why they equal a seeded draw. Possible neutral explanations: the figure was made with illustrative or placeholder data; the 50 values are real runs that happen to be generated by a seeded procedure; the figure code generated them to display the Table 4 means. None is stated in the paper.
- The Table 2 SDs, which are smaller than the spread plotted in Figure 6 for the same variants.
- Whether the strip-plot jitter comes from a plotting library: the default of seaborn's strip plot (uniform, half-width 0.1 of the box spacing) would match, but the paper does not say which library drew the figure.
- Tables 2-6 and Figures 4-5 were not tested against this recipe or any generator beyond the original screen, so this repository makes no statement about them.

## Open checks

- The authors' code repository, announced for after acceptance, was not available to this reproduction (not fetched).
- Comparison with any earlier version (preprint, thesis) by the authors was not made.

## Technical notes

- `np.random.seed(42)` is NumPy's legacy `RandomState` (Mersenne Twister). `np.random.normal` uses the polar method on pairs of uniforms and caches the second value; 250 draws are an even number, so no cached value is left when the uniform draws start.
- The PDF stores coordinates as 32-bit floats, so the reproduced values agree to about 5e-08 F1 (0.00007 pt). The replay tolerances (1e-06 F1, 1e-05 box spacings) are about 20 times that. The replay kit generated by the screen counts 1 of 243 values as reproduced only because its tolerance for this figure is about 4e-08 in page units, finer than the 32-bit coordinates.
- Stream positions 0-249 are the normal draws; the uniform draws follow directly.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13120463.1/PMC13120463.1.pdf [page 21], y 'p21-fam0' | `np.random.seed(42)`, then `398.9167126448085 + -14.650230184713797 * np.random.standard_normal(50)` | — | 0–49 | 0 of 49 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13120463.1/PMC13120463.1.pdf [page 21], y 'p21-fam0' | `np.random.seed(42)`, then `382.8014542081825 + -14.650238435175783 * np.random.standard_normal(100)` | — | 50–99 | 0 of 48 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13120463.1/PMC13120463.1.pdf [page 21], y 'p21-fam0' | `np.random.seed(42)`, then `390.1265901974899 + -14.650232346085138 * np.random.standard_normal(150)` | — | 100–149 | 0 of 48 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13120463.1/PMC13120463.1.pdf [page 21], y 'p21-fam0' | `np.random.seed(42)`, then `453.1226220542369 + -14.65023208569122 * np.random.standard_normal(200)` | — | 150–199 | 0 of 49 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13120463.1/PMC13120463.1.pdf [page 21], y 'p21-fam0' | `np.random.seed(42)`, then `346.17585427916885 + -14.650233257749024 * np.random.standard_normal(250)` | — | 200–249 | 1 of 49 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Sensors-2026-PMC13120463-10.3390--s26082319-ablation-f1-boxplot.csv` | the 250 plotted points read from the PDF |
| `extract_figure_points.py` | reads the points, axes and boxes from `sources/10.3390--s26082319.pdf` |
| `axes.csv`, `boxes.csv` | grid lines and box centres; box elements drawn in the PDF |
| `replay.py` | regenerates the points with NumPy and compares; writes `compare.csv` |
| `compare.csv` | published, generated and difference for every point |
| `checks.py` | the supporting observations |
| `make_overlays.py`, `overlays/` | overlay figures |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python extract_figure_points.py   # needs sources/10.3390--s26082319.pdf (open access article PDF)
python replay.py
python checks.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "This research was funded by National Natural Science Foundation of China, grant number 61202479."
