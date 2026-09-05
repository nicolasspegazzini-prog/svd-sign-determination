"""
failure_cases.py -- seeded, deterministic demonstrations of the two failure
tiers of the orientation protocol (Section 5).  Ruling 4, 24 Aug 2026.

TIER 1  a component that is not individually defined.  First-derivative
        preprocessing drives component 4 below the noise floor and below the
        separation condition, so no individual vector exists and no orientation
        diagnostic applies.  Agreement is reported only to show that a low
        number here says nothing about any rule.

TIER 2  a component that IS defined but whose orientation is not reproducible
        under Bro corrected (two-sided).  Taken from the Table 1 generator
        itself: concentration seed 2, amplitude 0.625.  The two modes disagree
        in sign and project with near-equal strength, so the erratum's "negate
        the smaller" is decided by noise.  Maximum-magnitude and Bro as printed
        are both stable there.  This is a defect of the remedy, not of the rule
        it remedies, and it is not the regime Bro, Acar and Kolda anticipated
        (both modes weak).

No grid search.  Every matrix is generated from an explicit seed.
"""
import numpy as np, pandas as pd
import synthetic as S
from sign_diagnostics import (margin, pi_one_sided, pi_two_sided, pi_left, pi_right,
                              modes_disagree, mu_rec, sign_maxabs,
                              sign_bro_printed, sign_bro_corrected)
from resolution import noise_operator_norm, resolution_table

K = 3
TIER2_CONC_SEED, TIER2_AMP = 2, 0.625
NOISE_SEEDS = (11, 22, 33)
N_REAL = 800
RULES = {
    "maximum-magnitude":          lambda U, Vt, X: sign_maxabs(Vt[K]),
    "Bro as printed (one-sided)": lambda U, Vt, X: sign_bro_printed(Vt, X, K),
    "Bro corrected (two-sided)":  lambda U, Vt, X: sign_bro_corrected(U, Vt, X, K),
}


def describe(X0, noise, nk=6):
    n, m = X0.shape
    U0, s0, Vt0 = np.linalg.svd(X0, full_matrices=False)
    E = noise_operator_norm(noise, n, m)
    res, _ = resolution_table(s0, n, m, nk, noise=E, C=1.0)
    return dict(defined=bool(res["defined"].values[K]),
                above_noise=bool(res["above_noise"].values[K]),
                resolved=bool(res["resolved"].values[K]),
                gap_over_E=float(res["gap_over_noise"].values[K]),
                s_over_E=float(res["s_over_noise"].values[K]),
                mu=margin(Vt0[K]), pi1=pi_one_sided(Vt0, X0, K),
                pi2=pi_two_sided(U0, Vt0, X0, K),
                pi_left=pi_left(U0, X0, K), pi_right=pi_right(Vt0, X0, K),
                disagree=modes_disagree(U0, Vt0, X0, K), mu_rec=mu_rec(U0, Vt0, X0, K))


def agreement(X0, noise, rule, left_wins=False):
    U0, _, Vt0 = np.linalg.svd(X0, full_matrices=False)
    ref = rule(U0, Vt0, X0) * Vt0[K]
    out, lw = [], []
    for sd in NOISE_SEEDS:
        r = np.random.default_rng(sd)
        hit = wins = 0
        for _ in range(N_REAL):
            X = X0 + r.standard_normal(X0.shape) * noise
            U, _, Vt = np.linalg.svd(X, full_matrices=False)
            hit += (rule(U, Vt, X) * Vt[K] @ ref) > 0
            if left_wins:
                wins += modes_disagree(U, Vt, X, K) and pi_left(U, X, K) >= pi_right(Vt, X, K)
        out.append(100 * hit / N_REAL); lw.append(100 * wins / N_REAL)
    return (float(np.mean(out)), float(np.std(out, ddof=1)),
            float(np.mean(lw)), float(np.std(lw, ddof=1)))


def tier1_matrix(seed=20260824):
    nch, nob = 200, 80
    x = np.linspace(0, 1, nch)
    g = lambda mu, sd, amp: amp * np.exp(-0.5 * ((x - mu) / sd) ** 2)
    Sm = np.vstack([g(.3, .06, 1), g(.5, .08, .8), g(.7, .05, .6), g(.55, .09, .25)])
    rng = np.random.default_rng(seed)
    C = np.abs(rng.standard_normal((nob, 4))) * np.array([2, 1.5, 1, .6]) + .3
    return np.diff(C @ Sm, axis=1)          # first derivative along channels


def main():
    f = lambda v: f"{v:.4f}"
    print("=" * 78)
    print("TIER 2  -- defined component, orientation not reproducible under Bro corrected")
    print(f"          Table 1 generator, concentration seed {TIER2_CONC_SEED}, amplitude {TIER2_AMP}")
    print("=" * 78)
    X0 = S.noiseless(TIER2_AMP, TIER2_CONC_SEED)
    d = describe(X0, S.NOISE_SD)
    print(f"  defined {d['defined']}   gap/||E|| {d['gap_over_E']:.2f}   s/||E|| {d['s_over_E']:.2f}")
    print(f"  mu {f(d['mu'])}  pi1 {f(d['pi1'])}  pi2 {f(d['pi2'])}  "
          f"pi_L {f(d['pi_left'])}  pi_R {f(d['pi_right'])}  disagree {d['disagree']}  mu_rec {f(d['mu_rec'])}")
    rows = []
    for name, rule in RULES.items():
        m, sd, lw, lwsd = agreement(X0, S.NOISE_SD, rule, left_wins=(name.startswith("Bro corrected")))
        extra = f"   (left mode wins reconciliation {lw:.1f} +- {lwsd:.1f} %)" if name.startswith("Bro corrected") else ""
        print(f"  {name:28s}: {m:5.1f} +- {sd:.1f} %   ({len(NOISE_SEEDS)} seeds x {N_REAL}){extra}")
        if name.startswith("Bro corrected"):
            rows.append(dict(tier=2, case="Seed 2, amplitude 0.625 (Table 1b)", matrix=f"{X0.shape[0]} × {X0.shape[1]}",
                             defined=d["defined"], s_over_E=d["s_over_E"], gap_over_E=d["gap_over_E"],
                             pi2=d["pi2"], mu_rec=d["mu_rec"], bro_corrected_mean=m, bro_corrected_sd=sd))

    print()
    print("=" * 78)
    print("TIER 1  -- component not individually defined; diagnostics inapplicable")
    print("=" * 78)
    X1 = tier1_matrix()
    eff = 0.02 * np.sqrt(2)               # differencing amplifies white noise by sqrt(2)
    d = describe(X1, eff, nk=8)
    m, sd, _, _ = agreement(X1, eff, RULES["Bro corrected (two-sided)"])
    print(f"  matrix {X1.shape} after first differencing along channels")
    print(f"  defined {d['defined']}   above_noise {d['above_noise']}   resolved {d['resolved']}")
    print(f"  s/||E|| {d['s_over_E']:.2f}   gap/||E|| {d['gap_over_E']:.2f}   pi2 {f(d['pi2'])}")
    print(f"  Bro corrected : {m:.1f} +- {sd:.1f} %  -- reported only to show the diagnostic must not be consulted")
    rows.append(dict(tier=1, case="First-derivative matrix", matrix=f"{X1.shape[0]} × {X1.shape[1]}",
                     defined=d["defined"], s_over_E=d["s_over_E"], gap_over_E=d["gap_over_E"],
                     pi2=d["pi2"], mu_rec=(d["mu_rec"] if d["disagree"] else np.nan),
                     bro_corrected_mean=m, bro_corrected_sd=sd))
    df = pd.DataFrame(rows).sort_values("tier", ascending=False)
    df.to_csv("failure_cases.csv", index=False)
    md = ["| Tier | Case | Matrix | Defined | s<sub>4</sub>/‖**E**‖<sub>2</sub> | g<sub>4</sub>/‖**E**‖<sub>2</sub> | π<sub>2</sub> | μ<sub>rec</sub> | Bro corrected |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        mr = "—" if np.isnan(r.mu_rec) else f"{r.mu_rec:.3f}"
        md.append(f"| {r.tier} | {r.case} | {r.matrix} | {'yes' if r.defined else 'no'} | {r.s_over_E:.2f} | {r.gap_over_E:.2f} | "
                  f"{r.pi2:.3f} | {mr} | {r.bro_corrected_mean:.1f} ± {r.bro_corrected_sd:.1f}% |")
    open("table_s4.md", "w").write("\n".join(md) + "\n")
    print("\nfailure_cases.csv and table_s4.md written")


if __name__ == "__main__":
    main()
