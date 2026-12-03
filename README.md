# Limits of Sign Conventions in the Singular Value Decomposition of Spectroscopic Data — code and computed outputs

Nicolas Spegazzini, VTT Technical Research Centre of Finland Ltd, Optical Sensing Systems, Oulu, Finland.
Companion repository for the manuscript *Limits of Sign Conventions in the Singular Value Decomposition of Spectroscopic Data: Failure Regimes and Practical Diagnostics* (arXiv preprint; ID to be added).

Everything in the paper is produced by the scripts below. Simulated results regenerate from explicit seeds;
experimental results regenerate from two data files that are **not** distributed here (see *Data policy*).

## License

MIT (see `LICENSE`), copyright 2026 Nicolas Spegazzini. `signflip_matlab_port.py` is a transcription of `sign_flip.m`, (c) 2007 R. Bro, E. Acar, T.G. Kolda (MATLAB Central File Exchange entry 22118), and remains subject to the terms of its original distribution.

## Requirements

Python 3.12 or later with NumPy, SciPy, pandas, Matplotlib and Pillow. No other dependency. All scripts run from
this directory as `python3 script.py`; they read and write files in the working directory.

`requirements.txt` pins the versions under which the shipped outputs were generated (NumPy 2.4.4, SciPy 1.17.1,
pandas 3.0.2, Matplotlib 3.10.8). Under those versions every script regenerates its files byte for byte and every
figure pixel for pixel. Under the newer versions tested (NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, Matplotlib 3.11.2)
the numerical outputs agree to floating-point round-off (largest relative difference 3e-11, every tabulated value
identical) and the figure layout shifts by one to four pixels.

## Analysis modules

| File | Content |
|---|---|
| `sign_diagnostics.py` | Four diagnostics (amplitude margin μ, one- and two-sided projection strengths π₁/π₂, reconciliation margin μ_rec), minority-sign fraction ν, high-frequency energy fraction h, the sign rules, `agreement()` between the two conventions in use. Self-test: `python3 sign_diagnostics.py`. |
| `bro_two_sided.py` | Bro–Acar–Kolda projection rule, *as printed* (one-sided, Figure 3 of the 2008 paper) and *corrected* (erratum, two-sided). |
| `resolution.py` | Noise-scale estimators (Marchenko–Pastur, channel difference), noise operator norm, resolution criterion g_k > C‖E‖₂, subspace matching. |
| `synthetic.py` | Seeded generator of the simulated matrices (60 × 256, four Gaussian bands, σ = 0.06). |
| `signflip_matlab_port.py` | Literal transcription of the two-way branch of `sign_flip.m`, (c) 2007 R. Bro, E. Acar, T.G. Kolda, MATLAB Central File Exchange entry 22118; verification material only, used in no table; subject to the terms of its original distribution (see `LICENSE`). |

## Scripts, outputs and where they appear in the manuscript

| Script | Writes | Manuscript | Needs experimental data |
|---|---|---|---|
| `run_benchmark.py` | `benchmark_table1.csv`, `noise_floor.txt`, `log_table1a.txt` | Table 1, Figure 2(a) | no |
| `run_table1b.py` | `benchmark_table1b.csv`, `log_table1b.txt` | Table S1, Figure 2(b) | no |
| `run_sweep.py` | `sweep_seed2.csv`, `sweep_seed7.csv`, `log_sweep.txt` | Tables 2 and S2, Figure 2(c) | no |
| `run_noise_floor.py` | `noise_floor.txt` | Results, simulated data (one-shot, without the full primary-sweep run) | no |
| `b3_test.py`, `b3_test2.py` | `log_b3.txt`, `table_s3.csv`, `table_s3.md` | Results, simulated data (rates below 50%), Supplementary Note S2, Table S3 | no |
| `failure_cases.py` | `failure_cases.csv`, `table_s4.md`, `log_failure_cases.txt` | Discussion, Supplementary Note S3, Table S5 | no |
| `ftir_analysis.py` | `ftir_table2.csv`, `ftir_structure.csv`, `ftir_negatives.csv`, `log_table2.txt` | Table 3, Results (mid-infrared data) | yes |
| `nir_analysis.py` | `nir_tableD.csv`, `nir_tableM.csv`, `nir_augmentation.csv`, `nir_matching*.csv`, `nir_overlap.csv`, `log_table3.txt` | Table S4, Results (near-infrared data) | yes |
| `perturb_D.py` | `perturb_experimental.csv` | Table 4 | yes |
| `make_figure1.py` … `make_figure4.py` | `figure1.png` … `figure4.png` (400 dpi, RGB) | Figures 1–4 | Figures 1, 3, 4: yes; Figure 2: no |
| `export_tiff.py` | the four PNG files again and `Figure1.tif` … `Figure4.tif` (RGB, LZW, 800 dpi), the files uploaded to the journal; the TIFF files are not kept in the repository | Figures 1–4 | yes |
| `build_tex.py`, `convert.py`, `test_convert_i3.py` | LaTeX source of the manuscript from its Markdown master; converter regression tests | — | no |

The CSV, TXT and MD files in this directory are the outputs actually used in the manuscript, which was built only
from trees that regenerate every artifact. File names keep the working labels under which the outputs were first
generated; the table above gives the item of the manuscript that each one feeds.

## Data policy

The two experimental datasets — `data_test_625_49.csv` (the mid-infrared dataset of the manuscript, recorded by
FTIR spectroscopy; 49 × 625, diphenylurethane synthesis) and `calculo_sin_ss_variacionBlanchet.mat` (the
near-infrared dataset; 206 × 351 and 208 × 351, spiroorthoester synthesis) — are available from the author on
reasonable request (nicolas.spegazzini@vtt.fi). Files and scripts for the mid-infrared dataset keep the working
label `ftir`. Scripts that need them stop with an explicit
message when the file is absent; every simulated result regenerates without them.

## Reproducing the figures

Under the pinned versions, `python3 make_figureN.py` regenerates `figureN.png` pixel-identical to the file shipped
here, given the data files (Figures 1, 3, 4) or the CSV outputs above (Figure 2). Figure styling is centralized in
`style.py`: palette, sans-serif lettering (DejaVu Sans, shipped with Matplotlib) and panel placement in inches.
Figures 2 and 3 are drawn for one journal column and Figures 1 and 4 for two.
