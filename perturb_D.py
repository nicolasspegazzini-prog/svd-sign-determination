"""
perturb_D.py -- does a low reconciliation margin on REAL data actually make the
orientation unreproducible?

The seven-seed replication and the sweeps establish that the erratum-corrected
rule fails as
mu_rec -> 0 on simulated data.  Three experimental components sit inside that
regime: FTIR k = 4 (mu_rec = 0.056), D k = 4 (0.009) and D k = 6 (0.030).
Whether they actually degrade is a separate question from whether they sit in
the regime, and it must be measured rather than inferred.

Method: perturb the experimental matrix itself with Gaussian noise at each of
the two sigma estimates of the Implementation section, redecompose, and record how often each
rule reproduces the orientation it assigns to the unperturbed matrix.

The point of running both sigma values is that this is the one conclusion in
the paper that changes materially across the sigma range.

Writes perturb_experimental.csv.
"""
import numpy as np, pandas as pd, scipy.io as sio
from bro_two_sided import (sign_bro_corrected, sign_bro_printed,
                           mu_rec, modes_disagree, pi_two_sided)
from sign_diagnostics import sign_maxabs, margin
from resolution import (sigma_mp, sigma_channel_diff, noise_operator_norm,
                        resolution_table)

MAT = "calculo_sin_ss_variacionBlanchet.mat"
CSV = "data_test_625_49.csv"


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
RANK_FOR_SIGMA = 3          # r/n well inside the admissible range for both matrices
N_REAL = 300
SEEDS = (11, 22, 33)

RULES = {
    "maxabs":        lambda U, Vt, X, k: sign_maxabs(Vt[k]),
    "bro_printed":   lambda U, Vt, X, k: sign_bro_printed(Vt, X, k),
    "bro_corrected": lambda U, Vt, X, k: sign_bro_corrected(U, Vt, X, k),
}


def load():
    require_data(MAT); require_data(CSV)
    m = sio.loadmat(MAT)
    X = pd.read_csv(CSV, index_col=0).values.T
    return [("FTIR", X), ("D", m["Real"]), ("M", m["MJ"])]


def agreement(X0, k, sigma):
    """Fraction of perturbed decompositions reproducing the unperturbed orientation."""
    U0, s0, Vt0 = np.linalg.svd(X0, full_matrices=False)
    ref = {r: f(U0, Vt0, X0, k) * Vt0[k] for r, f in RULES.items()}
    per = {r: [] for r in RULES}
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        hit = {r: 0 for r in RULES}
        for _ in range(N_REAL):
            X = X0 + rng.standard_normal(X0.shape) * sigma
            U, _, Vt = np.linalg.svd(X, full_matrices=False)
            for r, f in RULES.items():
                hit[r] += (f(U, Vt, X, k) * Vt[k] @ ref[r]) > 0
        for r in RULES:
            per[r].append(100 * hit[r] / N_REAL)
    return {r: (float(np.mean(v)), float(np.std(v, ddof=1))) for r, v in per.items()}


def main():
    rows = []
    for tag, X0 in load():
        n, m = X0.shape
        U0, s0, Vt0 = np.linalg.svd(X0, full_matrices=False)
        sig = {"MP": sigma_mp(s0, n, m),
               "channel_diff": sigma_channel_diff(X0, RANK_FOR_SIGMA)}
        print(f"\n{tag} {X0.shape}   sigma_MP {sig['MP']:.3e}   "
              f"sigma_chan-diff(r={RANK_FOR_SIGMA}) {sig['channel_diff']:.3e}   "
              f"ratio {sig['channel_diff']/sig['MP']:.2f}x")
        # A component must be individually DEFINED before any orientation
        # diagnostic is meaningful.  Gate on the conservative union: defined
        # under BOTH sigma estimates.  Without this the loop reports rates for
        # components that have no individual vector to orient.
        ok = np.ones(8, bool)
        for s_ in sig.values():
            E = noise_operator_norm(s_, n, m)
            ok &= resolution_table(s0, n, m, 8, noise=E, C=1.0)[0]["defined"].values
        print(f"  defined under both sigma estimates: k = "
              f"{[i+1 for i in range(8) if ok[i]]}")
        for k in range(8):
            if not ok[k]:
                continue                      # no individual vector exists
            if not modes_disagree(U0, Vt0, X0, k):
                continue                      # mu_rec undefined; Step 3 never fires
            mr = mu_rec(U0, Vt0, X0, k)
            for lab, s in sig.items():
                a = agreement(X0, k, s)
                rows.append(dict(data=tag, k=k + 1, sigma=lab, sigma_value=s,
                                 mu=margin(Vt0[k]), pi2=pi_two_sided(U0, Vt0, X0, k),
                                 mu_rec=mr,
                                 **{f"{r}_mean": a[r][0] for r in RULES},
                                 **{f"{r}_sd": a[r][1] for r in RULES}))
                print(f"  k={k+1}  mu_rec {mr:.4f}  sigma {lab:12s} | "
                      + "  ".join(f"{r} {a[r][0]:5.1f}+-{a[r][1]:3.1f}%" for r in RULES))
    df = pd.DataFrame(rows)
    df.to_csv("perturb_experimental.csv", index=False)
    print("\nperturb_experimental.csv written")
    deg = df[df.bro_corrected_mean < 95]
    print("components whose corrected orientation degrades below 95%:")
    print(deg[["data", "k", "sigma", "mu_rec", "bro_corrected_mean"]].to_string(index=False)
          if len(deg) else "  none")


if __name__ == "__main__":
    main()
