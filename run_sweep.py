"""
run_sweep.py -- the mechanism sweep: the full amplitude sweep for two
concentration seeds, tracking the two projection sums separately.

Shows WHICH quantity drives each rule's failure:
  Bro as printed  fails where s_right crosses zero          (pi_1 -> 0)
  Bro corrected   fails where s_left and s_right disagree in sign AND are
                  near-equal in magnitude                    (mu_rec -> 0)
and that pi_2 does not separate the cases: at nearly equal pi_2 the
corrected rule can be at 94% or at 42%.
Three rules, 400 realisations per amplitude, noise seed 7.
Writes sweep_seed7.csv and sweep_seed2.csv.
"""
import numpy as np, pandas as pd
import synthetic as S
from sign_diagnostics import (margin, pi_one_sided, pi_two_sided, pi_left, pi_right,
                              modes_disagree, mu_rec, sign_maxabs,
                              sign_bro_printed, sign_bro_corrected)
from resolution import noise_operator_norm, resolution_table
import bro_two_sided as B

SEEDS = (7, 2)
AMPS = np.linspace(0.30, 1.00, 29)
N = 400
K = 3
RULES = {
    "maxabs":        lambda U, Vt, X: sign_maxabs(Vt[K]),
    "bro_printed":   lambda U, Vt, X: sign_bro_printed(Vt, X, K),
    "bro_corrected": lambda U, Vt, X: sign_bro_corrected(U, Vt, X, K),
}


def row(amp, seed):
    X0 = S.noiseless(amp, seed)
    n, m = X0.shape
    U0, s0, Vt0 = np.linalg.svd(X0, full_matrices=False)
    E = noise_operator_norm(S.NOISE_SD, n, m)
    res, _ = resolution_table(s0, n, m, 6, noise=E, C=1.0)
    sl0, sr0 = B.s_left(U0, X0, K)[0], B.s_right(Vt0, X0, K)[0]
    ref = {r: f(U0, Vt0, X0) * Vt0[K] for r, f in RULES.items()}
    rng = np.random.default_rng(7)
    acc = {r: 0 for r in RULES}; opp = left = 0
    for _ in range(N):
        X = S.realisation(amp, rng, seed)
        U, _, Vt = np.linalg.svd(X, full_matrices=False)
        d = modes_disagree(U, Vt, X, K)
        opp += d; left += d and pi_left(U, X, K) >= pi_right(Vt, X, K)
        for r, f in RULES.items():
            acc[r] += (f(U, Vt, X) * Vt[K] @ ref[r]) > 0
    return dict(conc_seed=seed, amp=float(amp), s4=float(s0[K]),
                gap_over_E=float(res["gap_over_noise"].values[K]),
                defined=bool(res["defined"].values[K]),
                sign_s_left=int(np.sign(sl0)), sign_s_right=int(np.sign(sr0)),
                mu=margin(Vt0[K]), pi1=pi_one_sided(Vt0, X0, K),
                pi2=pi_two_sided(U0, Vt0, X0, K),
                pi_left=pi_left(U0, X0, K), pi_right=pi_right(Vt0, X0, K),
                mu_rec=mu_rec(U0, Vt0, X0, K),
                frac_disagree=opp / N, frac_left_wins=left / N,
                **{f"{r}": 100 * acc[r] / N for r in RULES})


def main():
    for seed in SEEDS:
        df = pd.DataFrame([row(a, seed) for a in AMPS])
        df.to_csv(f"sweep_seed{seed}.csv", index=False)
        print(f"\nconcentration seed {seed}")
        print(df[["amp", "gap_over_E", "sign_s_left", "sign_s_right", "pi1", "pi2",
                  "mu_rec", "frac_left_wins", "maxabs", "bro_printed", "bro_corrected"]]
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
