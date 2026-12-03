"""
ftir_analysis.py -- diagnostics and structure test for the FTIR dataset.
Writes ftir_table2.csv, ftir_structure.csv and ftir_negatives.csv.

The CSV as stored is 625 (wavenumber) x 49 (time); it is transposed here to the
49 x 625 observations-by-channels convention used throughout the paper.
"""
import numpy as np, pandas as pd
from sign_diagnostics import svd_with_diagnostics, agreement, hf, hf_null
from resolution import (resolution_table, label_blocks, blocks_from_gaps,
                        tolerance_sweep, noise_operator_norm, sigma_mp,
                        sigma_profile)

DATA = "data_test_625_49.csv"   # <-- edit path as needed


def require_data(path):
    """Fail with an explicit message when an experimental data file is absent.
    The experimental datasets are not distributed with the code; they are
    available from the author on reasonable request (nicolas.spegazzini@vtt.fi).
    Every simulated result regenerates without them."""
    import os
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Experimental data file '{path}' not found in the working directory. "
            "The experimental datasets are not distributed with this repository; "
            "they are available from the author on reasonable request "
            "(nicolas.spegazzini@vtt.fi). Place the file next to the scripts and re-run. "
            "All simulated results (the simulated tables and Figure 2) regenerate without it.")
NK = 8
C_NOISE = 1.0    # a gap must exceed C * ||E||_2 for a component to be resolved
SIGMA_RANKS = (2, 3, 4, 5, 6, 8, 10, 12)   # truncations profiled; no single value is adopted
# Tables are tabulated under the Marchenko-Pastur estimate, which is published,
# citable and validated on data of known noise level.  The channel-difference
# profile is printed alongside so the RANGE over which the result holds is
# visible.  sigma is not identifiable here to better than about a factor of two.


def load(path=DATA):
    require_data(path)
    df = pd.read_csv(path, index_col=0)
    wavenumber = df.index.values.astype(float)
    time = df.columns.values.astype(float)
    X = df.values.T                       # 49 x 625
    return X, time, wavenumber


def main():
    X, time, wn = load()
    U, s, Vt, d = svd_with_diagnostics(X, NK)
    prof = sigma_profile(X, SIGMA_RANKS, NK)
    E = noise_operator_norm(sigma_mp(s, *X.shape), *X.shape)
    res, _ = resolution_table(s, X.shape[0], X.shape[1], NK, noise=E, C=C_NOISE)
    ok = res["defined"].values
    mask = lambda a: np.where(ok, np.asarray(a, float), np.nan)
    # The raw sign each rule returns depends on the arbitrary orientation the
    # SVD routine happens to produce.  Only the AGREEMENT between rules is
    # invariant, so orientations are reported relative to the maximum-magnitude
    # convention, which is fixed to + by construction.
    #
    # Three rules are tabulated by name: maximum-magnitude, Bro as printed
    # (one-sided), Bro corrected (two-sided).  The `maxabs_vs_corrected` column
    # records agreement between the two conventions IN USE (maximum-magnitude,
    # Bro corrected).  Bro as printed is EXCLUDED from it on purpose: it is the
    # typo, not a convention anyone intends to apply.  State this in the caption.
    rel = {r: d[r + "_rel"].astype(int) for r in ("bro_printed", "bro_corrected")}
    # mu, nu and pi are properties of an INDIVIDUAL singular vector.  Where a
    # component is unresolved or below the noise floor no such vector exists,
    # so the diagnostic is reported as NaN rather than as a computable number.
    agr = [agreement(d, i) if ok[i] else "undefined" for i in range(NK)]
    t2 = pd.DataFrame({"k": np.arange(1, NK + 1), "s": s[:NK],
                       "gap_over_noise": res["gap_over_noise"],
                       "s_over_noise": res["s_over_noise"],
                       "above_noise": res["above_noise"],
                       "resolved": res["resolved"], "defined": res["defined"],
                       "nu": mask(d["nu"]), "mu": mask(d["mu"]),
                       "pi1": mask(d["pi1"]), "pi2": mask(d["pi2"]),
                       "pi_left": mask(d["pi_left"]), "pi_right": mask(d["pi_right"]),
                       "mu_rec": mask(d["mu_rec"]),
                       "maxabs_rel": np.where(ok, 1, np.nan),
                       "bro_printed_rel": np.where(ok, rel["bro_printed"], np.nan),
                       "bro_corrected_rel": np.where(ok, rel["bro_corrected"], np.nan),
                       "maxabs_vs_corrected": agr})
    t2.to_csv("ftir_table2.csv", index=False)

    st = pd.DataFrame({"k": np.arange(1, NK + 1),
                       "defined": res["defined"],
                       "hf_obs_time": mask([hf(U[:, k]) for k in range(NK)]),
                       "hf_spec": mask([hf(Vt[k]) for k in range(NK)])})
    st.to_csv("ftir_structure.csv", index=False)

    # where the non-negativity hypothesis is violated
    neg = X < 0
    cols = np.where(neg.any(0))[0]
    blocks, start, prev = [], cols[0], cols[0]
    for c in cols[1:]:
        if c != prev + 1:
            blocks.append((start, prev))
            start = c
        prev = c
    blocks.append((start, prev))
    nb = pd.DataFrame([{"wn_high": wn[a], "wn_low": wn[b],
                        "n_channels": b - a + 1,
                        "n_negatives": int(neg[:, a:b + 1].sum())}
                       for a, b in blocks])
    nb.to_csv("ftir_negatives.csv", index=False)

    print(f"X {X.shape}   negative entries {100*(X<0).mean():.1f}%   "
          f"min {X.min():.4f}  max {X.max():.4f}")
    print("\nsigma is not identifiable to better than ~2x; profile over "
          "truncation rank:")
    print(prof.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nTABULATED BELOW: Marchenko-Pastur estimate, ||E||_2 = {E:.5g}")
    print("blocks:", " | ".join(label_blocks(
        blocks_from_gaps(s, NK, E, C_NOISE), "k")))
    print("\npartition sweep")
    print(tolerance_sweep(s, NK, "k", E=E).to_string(index=False))
    print()
    print(t2.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    nd = t2.loc[~t2.defined, "k"].tolist()
    print(f"components with no individually defined singular vector: "
          f"{nd or 'none'} -- diagnostics for these are NaN by construction")
    print()
    print(st.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"  hf white-noise null  n={X.shape[0]} "
          f"{tuple(round(x,3) for x in hf_null(X.shape[0],3000))}"
          f"   n={X.shape[1]} {tuple(round(x,3) for x in hf_null(X.shape[1],3000))}")
    print()
    print("non-negativity violations, largest %.5f of max %.4f (%.2f%% of scale)"
          % (abs(X.min()), X.max(), 100*abs(X.min())/X.max()))
    print(nb.to_string(index=False))


if __name__ == "__main__":
    main()
