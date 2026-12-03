"""
b3_test2.py -- lobe-flatness mechanism at the low-mu point of all seven
concentration seeds (the lobe-flatness table of the supplement).

For each seed, at the amplitude minimising mu_4 (the low-mu point of the seven-seed replication):
    n+, n-      number of entries of the noiseless reference v4 within tau of
                its positive and negative extreme, tau = sigma/s_4 (b3_test.py)
    surrogate   P(maximum-magnitude rule selects the positive lobe) when the
                noiseless reference v4 is perturbed by independent Gaussian
                noise of the first-order per-entry variance (first_order_sd in
                b3_test.py), 20 000 draws, NO decomposition performed
    full SVD    the same probability from the full pipeline: noisy matrices
                decomposed, five streams x 400 realisations, as in the replication
    agreement   the agreement rate of the replication, recomputed in the same loop
Writes table_s3.csv and table_s3.md (markdown rows for the manuscript).
"""
import numpy as np, pandas as pd
import synthetic as S
from sign_diagnostics import sign_maxabs, margin
from b3_test import first_order_sd, tau_of, K, NOISE_SEEDS, N

POINTS = [(7, 0.400), (42, 0.425), (1, 0.350), (2, 0.300), (3, 0.425), (4, 0.350), (5, 0.450)]
N_SURROGATE = 20_000


def main():
    rows = []
    for seed, amp in POINTS:
        X0 = S.noiseless(amp, seed)
        U0, s0, Vt0 = np.linalg.svd(X0, full_matrices=False)
        v = Vt0[K] * sign_maxabs(Vt0[K])
        ip, im = int(np.argmax(v)), int(np.argmin(v))
        ap, am = v[ip], -v[im]
        tau = tau_of(s0)
        n_p, n_m = int(np.sum(v > ap - tau)), int(np.sum(v < -am + tau))
        rng = np.random.default_rng(0)
        W = v[None, :] + rng.standard_normal((N_SURROGATE, v.size)) * first_order_sd(s0, Vt0, S.NOISE_SD)[None, :]
        surro = float(np.mean(v[np.argmax(np.abs(W), axis=1)] > 0))
        pos, agree = [], []
        for sd in NOISE_SEEDS:
            rng = np.random.default_rng(sd); p = a = 0
            for _ in range(N):
                X = S.realisation(amp, rng, seed)
                _, _, Vt = np.linalg.svd(X, full_matrices=False)
                w = Vt[K] * np.sign(Vt[K] @ v)
                p += v[int(np.argmax(np.abs(w)))] > 0
                a += (sign_maxabs(Vt[K]) * Vt[K] @ v) > 0
            pos.append(100 * p / N); agree.append(100 * a / N)
        rows.append(dict(seed=seed, amp=amp, mu=margin(v), a_plus=ap, a_minus=am, tau=tau,
                         n_plus=n_p, n_minus=n_m, surrogate=100 * surro,
                         full_svd=float(np.mean(pos)), full_svd_sd=float(np.std(pos, ddof=1)),
                         agreement=float(np.mean(agree)), agreement_sd=float(np.std(agree, ddof=1))))
        print(f"seed {seed:3d} amp {amp:.3f} mu {margin(v):.4f} tau {tau:.4f} n+ {n_p:2d} n- {n_m:2d} | "
              f"surrogate {100*surro:5.1f}  full SVD {np.mean(pos):5.1f}+-{np.std(pos, ddof=1):.1f}  "
              f"agreement {np.mean(agree):5.1f}+-{np.std(agree, ddof=1):.1f}")
    df = pd.DataFrame(rows)
    df.to_csv("table_s3.csv", index=False)
    # full_svd and agreement coincide by construction (the reference is oriented
    # with its positive lobe selected); asserted, and one column is printed.
    assert all(abs(r["full_svd"] - r["agreement"]) < 1e-9 for r in rows)
    md = ["| Seed | Amplitude | μ<sub>4</sub> | τ | n<sub>+</sub> | n<sub>−</sub> | Surrogate | Full decomposition |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['seed']} | {r['amp']:.3f} | {r['mu']:.3f} | {r['tau']:.4f} | {r['n_plus']} | {r['n_minus']} | "
                  f"{r['surrogate']:.1f}% | {r['agreement']:.1f} ± {r['agreement_sd']:.1f}% |")
    open("table_s3.md", "w").write("\n".join(md) + "\n")
    print("\ntable_s3.csv and table_s3.md written")


if __name__ == "__main__":
    main()
