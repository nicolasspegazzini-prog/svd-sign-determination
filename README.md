# Limits of Sign Determination in Spectral Decomposition — code and computed outputs

Nicolas Spegazzini, VTT Technical Research Centre of Finland Ltd, Optical Sensing Systems, Oulu, Finland.
Companion repository for the manuscript *Limits of Sign Determination in Spectral Decomposition* (arXiv preprint; ID to be added).

Everything in the paper is produced by the scripts below. Simulated results regenerate from explicit seeds;
experimental results regenerate from two data files that are **not** distributed here (see *Data policy*).

## License

MIT (see `LICENSE`), copyright 2026 Nicolas Spegazzini. `signflip_matlab_port.py` is a transcription of `sign_flip.m`, (c) 2007 R. Bro, E. Acar, T.G. Kolda (MATLAB Central File Exchange entry 22118), and remains subject to the terms of its original distribution.

## Requirements

Python 3.12 with NumPy, SciPy, pandas, matplotlib and Pillow. No other dependency. All scripts run from this
directory as `python3 script.py`; they read and write files in the working directory.

## Analysis modules

| File | Content |
|---|---|
| `sign_diagnostics.py` | Four diagnostics (amplitude margin μ, one- and two-sided projection strengths π₁/π₂, reconciliation margin μ_rec), minority-sign fraction ν, high-frequency energy fraction h, the sign rules, `agreement()` between the two conventions in use. Self-test: `python3 sign_diagnostics.py`. |
| `bro_two_sided.py` | Bro–Acar–Kolda projection rule, *as printed* (one-sided, Figure 3 of the 2008 paper) and *corrected* (erratum, two-sided). |
| `resolution.py` | Noise-scale estimators (Marchenko–Pastur, channel difference), noise operator norm, resolution criterion g_k > C‖E‖₂, subspace matching. |
| `synthetic.py` | Seeded generator of the simulated matrices (60 × 256, four Gaussian bands, σ = 0.06). |
| `signflip_matlab_port.py` | Literal transcription of the two-way branch of `sign_flip.m`, (c) 2007 R. Bro, E. Acar, T.G. Kolda, MATLAB Central File Exchange entry 22118; verification material only, used in no table; subject to the terms of its original distribution (see `LICENSE`). |

## Scripts, outputs and where they appear in the paper

| Script | Writes | Paper | Needs experimental data |
|---|---|---|---|
| `run_benchmark.py` | `benchmark_table1.csv`, `noise_floor.txt`, `log_table1a.txt` | Table 1a, Figure 2(a) | no |
| `run_table1b.py` | `benchmark_table1b.csv`, `log_table1b.txt` | Tables 1b, S1; Figure 2(b) | no |
| `run_sweep.py` | `sweep_seed2.csv`, `sweep_seed7.csv`, `log_sweep.txt` | Tables 1c, S2; Figure 2(c) | no |
| `run_noise_floor.py` | `noise_floor.txt` | Section 4.1 (one-shot, without the full Table 1a run) | no |
| `b3_test.py`, `b3_test2.py` | `log_b3.txt`, `table_s3.csv`, `table_s3.md` | Section 4.1 (rates below 50%), Table S3 | no |
| `failure_cases.py` | `failure_cases.csv`, `table_s4.md`, `log_failure_cases.txt` | Section 5, Supplementary Note S2, Table S4 | no |
| `ftir_analysis.py` | `ftir_table2.csv`, `ftir_structure.csv`, `ftir_negatives.csv`, `log_table2.txt` | Table 2, Section 4.2 | yes |
| `nir_analysis.py` | `nir_tableD.csv`, `nir_tableM.csv`, `nir_augmentation.csv`, `nir_matching*.csv`, `nir_overlap.csv`, `log_table3.txt` | Table 3, Section 4.3 | yes |
| `perturb_D.py` | `perturb_experimental.csv` | Table 4 | yes |
| `make_figure1.py` … `make_figure4.py` | `figure1.png` … `figure4.png` (400 dpi, RGB) | Figures 1–4 | Figures 1, 3, 4: yes; Figure 2: no |
| `build_tex.py`, `convert.py`, `test_convert_i3.py` | LaTeX source of the manuscript from its Markdown master; converter regression tests | — | no |

The CSV, TXT and MD files in this directory are the outputs actually used in the paper. Re-running a script must
reproduce its file exactly (the manuscript was built only from trees that regenerate every artefact).

## Data policy

The two experimental datasets — `data_test_625_49.csv` (FTIR, 49 × 625, diphenylurethane synthesis) and
`calculo_sin_ss_variacionBlanchet.mat` (NIR, 206 × 351 and 208 × 351, spiroorthoester synthesis) — are available
from the author on reasonable request (nicolas.spegazzini@vtt.fi). Scripts that need them stop with an explicit
message when the file is absent; every simulated result regenerates without them.

## Reproducing the figures

`python3 make_figureN.py` regenerates `figureN.png` pixel-identical to the file shipped here, given the data
files (Figures 1, 3, 4) or the CSV outputs above (Figure 2). Figure styling is centralised in `style.py`.
