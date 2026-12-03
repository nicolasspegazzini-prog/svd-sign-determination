"""
run_table1b.py -- the seven-seed replication: the failure pattern across SEVEN
independent concentration matrices (ruling 2, 24 Aug 2026).

For each concentration seed the amplitude sweep 0.30-1.00 (29 points) is
scanned for four points, each the minimum of one diagnostic on the NOISELESS
component 4:
    low_mu       argmin mu        -- where maximum-magnitude should fail
    low_pi1      argmin pi_1      -- where Bro as printed should fail
    low_pi2      argmin pi_2      -- the diagnostic the briefing proposed
    low_mu_rec   argmin mu_rec    -- over amplitudes where the modes disagree;
                                    where Bro corrected should fail
Agreement of all three named rules is measured at each point: five noise
streams x 400 realisations.  Every point is gated by the resolution criterion
with sigma = NOISE_SD known exactly.  Writes benchmark_table1b.csv.
"""
import numpy as np, pandas as pd
from sign_diagnostics import (margin, pi_one_sided, pi_two_sided, pi_left, pi_right,
                              modes_disagree, mu_rec, sign_maxabs,
                              sign_bro_printed, sign_bro_corrected)
from resolution import noise_operator_norm, resolution_table
import synthetic as S

SEEDS = [7, 42, 1, 2, 3, 4, 5]
AMPS = np.linspace(0.30, 1.00, 29)
NOISE_SEEDS = [11, 22, 33, 44, 55]
N = 400
K = 3
NK = 6
RULES = {
    "maxabs":        lambda U, Vt, X: sign_maxabs(Vt[K]),
    "bro_printed":   lambda U, Vt, X: sign_bro_printed(Vt, X, K),
    "bro_corrected": lambda U, Vt, X: sign_bro_corrected(U, Vt, X, K),
}


def diagnostics(amp, seed):
    X0 = S.noiseless(amp, seed)
    n, m = X0.shape
    U0, s0, Vt0 = np.linalg.svd(X0, full_matrices=False)
    E = noise_operator_norm(S.NOISE_SD, n, m)
    res, _ = resolution_table(s0, n, m, NK, noise=E, C=1.0)
    return dict(amp=float(amp), s4=float(s0[K]),
                gap_over_E=float(res["gap_over_noise"].values[K]),
                defined=bool(res["defined"].values[K]),
                mu=margin(Vt0[K]), pi1=pi_one_sided(Vt0, X0, K),
                pi2=pi_two_sided(U0, Vt0, X0, K),
                pi_left=pi_left(U0, X0, K), pi_right=pi_right(Vt0, X0, K),
                disagree=modes_disagree(U0, Vt0, X0, K),
                mu_rec=mu_rec(U0, Vt0, X0, K))


def agreement(amp, seed):
    X0 = S.noiseless(amp, seed)
    U0, _, Vt0 = np.linalg.svd(X0, full_matrices=False)
    ref = {n: f(U0, Vt0, X0) * Vt0[K] for n, f in RULES.items()}
    per = {n: [] for n in RULES}
    for sd in NOISE_SEEDS:
        rng = np.random.default_rng(sd)
        acc = {n: 0 for n in RULES}
        for _ in range(N):
            X = S.realisation(amp, rng, seed)
            U, _, Vt = np.linalg.svd(X, full_matrices=False)
            for n, f in RULES.items():
                acc[n] += (f(U, Vt, X) * Vt[K] @ ref[n]) > 0
        for n in RULES:
            per[n].append(100 * acc[n] / N)
    out = {}
    for n in RULES:
        out[f"{n}_mean"] = float(np.mean(per[n]))
        out[f"{n}_sd"] = float(np.std(per[n], ddof=1))
    return out


def main():
    rows = []
    for seed in SEEDS:
        sweep = pd.DataFrame([diagnostics(a, seed) for a in AMPS])
        picks = {"low_mu": sweep.mu.idxmin(), "low_pi1": sweep.pi1.idxmin(),
                 "low_pi2": sweep.pi2.idxmin(),
                 "low_mu_rec": sweep.loc[sweep.disagree, "mu_rec"].idxmin()}
        for point, i in picks.items():
            d = sweep.loc[i].to_dict()
            rec = {"conc_seed": seed, "point": point, **d, **agreement(d["amp"], seed)}
            rows.append(rec)
            print(f"seed {seed:3d} {point:10s} amp {d['amp']:.3f} gap/E {d['gap_over_E']:.2f} "
                  f"mu {d['mu']:.4f} pi1 {d['pi1']:.4f} pi2 {d['pi2']:.4f} "
                  f"mu_rec {d['mu_rec']:.4f} | maxabs {rec['maxabs_mean']:5.1f}  "
                  f"printed {rec['bro_printed_mean']:5.1f}  corrected {rec['bro_corrected_mean']:5.1f}")
    pd.DataFrame(rows).to_csv("benchmark_table1b.csv", index=False)
    print("\nbenchmark_table1b.csv written")


if __name__ == "__main__":
    main()
