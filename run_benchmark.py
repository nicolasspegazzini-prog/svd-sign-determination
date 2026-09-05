"""
run_benchmark.py -- regenerates benchmark_table1.csv (Table 1 / Figure 2).

Three named rules, five independent noise streams of 800 realisations per
amplitude, concentration seed synthetic.CONC_SEED.  Runtime ~3 min.

Columns
  amplitude, s4, mu, pi1, pi2
  maxabs_mean, maxabs_sd              maximum-magnitude
  bro_printed_mean, bro_printed_sd    Bro as printed (one-sided)
  bro_corrected_mean, bro_corrected_sd  Bro corrected (two-sided)

Agreement is measured RELATIVE to the orientation each rule assigns on the
noiseless matrix, so it is invariant to the arbitrary sign the SVD routine
returns.  Diagnostics mu, pi1, pi2 are those of the noiseless component.
"""
import numpy as np, pandas as pd
from sign_diagnostics import (margin, pi_one_sided, pi_two_sided, sign_maxabs,
                              sign_bro_printed, sign_bro_corrected)
from synthetic import realisation, noiseless, CONC_SEED

AMPS = [0.40, 0.43, 0.45, 0.48, 0.50, 0.55, 0.60, 0.65, 0.70, 0.73, 0.75, 0.80]
SEEDS = [11, 22, 33, 44, 55]
N = 800
K = 3                                   # zero-based index of the fourth component

RULES = {
    "maxabs":        lambda U, Vt, X: sign_maxabs(Vt[K]),
    "bro_printed":   lambda U, Vt, X: sign_bro_printed(Vt, X, K),
    "bro_corrected": lambda U, Vt, X: sign_bro_corrected(U, Vt, X, K),
}


def noise_floor():
    r = np.random.default_rng(99)
    return float(np.mean([np.linalg.svd(realisation(0.0, r), compute_uv=False)[K]
                          for _ in range(40)]))


def main():
    floor = noise_floor()
    rows = []
    for amp in AMPS:
        X0 = noiseless(amp)
        U0, s0, Vt0 = np.linalg.svd(X0, full_matrices=False)
        v0 = Vt0[K]
        ref = {n: f(U0, Vt0, X0) * v0 for n, f in RULES.items()}
        mu = margin(v0)
        pi1 = pi_one_sided(Vt0, X0, K)
        pi2 = pi_two_sided(U0, Vt0, X0, K)
        per = {n: [] for n in RULES}
        s4 = []
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            acc = {n: 0 for n in RULES}
            for _ in range(N):
                X = realisation(amp, rng)
                U, s, Vt = np.linalg.svd(X, full_matrices=False)
                s4.append(s[K]); v = Vt[K]
                for n, f in RULES.items():
                    acc[n] += (f(U, Vt, X) * v @ ref[n]) > 0
            for n in RULES:
                per[n].append(100 * acc[n] / N)
        row = dict(amplitude=amp, s4=np.mean(s4), mu=mu, pi1=pi1, pi2=pi2)
        for n in RULES:
            row[f"{n}_mean"] = np.mean(per[n])
            row[f"{n}_sd"] = np.std(per[n], ddof=1)
        rows.append(row)
        print(f"amp {amp:.2f}  s4 {row['s4']:.2f}  mu {mu:.4f}  pi1 {pi1:.4f}  "
              f"pi2 {pi2:.4f}  | maxabs {row['maxabs_mean']:5.1f}  "
              f"printed {row['bro_printed_mean']:5.1f}  "
              f"corrected {row['bro_corrected_mean']:5.1f}")
    df = pd.DataFrame(rows)
    df.to_csv("benchmark_table1.csv", index=False)
    with open("noise_floor.txt", "w") as fh:
        fh.write(f"{floor:.4f}\n")
    print(f"\nconc seed {CONC_SEED}; noise floor s4 = {floor:.3f}"
          "   -> benchmark_table1.csv written")


if __name__ == "__main__":
    main()
