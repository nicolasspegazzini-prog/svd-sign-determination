"""
b3_test.py -- seed 1, amplitude 0.350: why the maximum-magnitude agreement
rate is 29.8%, well below the 50% of a random orientation.

Tests the two competing extreme entries of the noiseless reference v4 over the
SAME five noise streams x 400 realisations used for the seven-seed
replication (run_table1b.py), and records
where the maximum of |v4| actually falls in each realisation.  All numbers
quoted in the simulation results for this seed are the means over the five streams
printed at the end.

tau is defined ONCE here (also imported by b3_test2.py):
    tau = sigma / s_4      (sigma = NOISE_SD known by construction; s_4 the
                            fourth singular value of the noiseless matrix)
This is the leading term of the first-order standard deviation of every
entry of v4; the exact first-order per-entry sd is in first_order_sd().
Writes log_b3.txt.
"""
import numpy as np
import synthetic as S
from sign_diagnostics import sign_maxabs, margin

K = 3
SEED, AMP = 1, 0.350
NOISE_SEEDS = (11, 22, 33, 44, 55)
N = 400


def first_order_sd(s0, Vt0, sigma):
    """First-order sd of each entry of v_K under iid Gaussian noise of sd sigma.
    Var_i = sum_{j<=4, j!=K} sigma^2 (s_j^2 + s_K^2)/(s_K^2 - s_j^2)^2 v_ji^2
            + (sigma^2 / s_K^2) (1 - sum_{j<=4} v_ji^2)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        var_c = sigma**2 * (s0[:4]**2 + s0[K]**2) / (s0[K]**2 - s0[:4]**2)**2
    var_c[K] = 0.0
    p_perp = 1.0 - (Vt0[:4]**2).sum(0)
    return np.sqrt((var_c[:, None] * Vt0[:4]**2).sum(0) + (sigma**2 / s0[K]**2) * p_perp)


def tau_of(s0, sigma=S.NOISE_SD):
    return sigma / s0[K]


def main():
    X0 = S.noiseless(AMP, SEED)
    U0, s0, Vt0 = np.linalg.svd(X0, full_matrices=False)
    v = Vt0[K] * sign_maxabs(Vt0[K])
    ip, im = int(np.argmax(v)), int(np.argmin(v))
    ap, am = v[ip], -v[im]
    tau = tau_of(s0)
    sd_i = first_order_sd(s0, Vt0, S.NOISE_SD)
    lk = (Vt0[:4]**2).sum(0) - Vt0[K]**2
    out = []
    out.append(f"seed {SEED} amp {AMP}  s = {np.round(s0[:5], 3)}")
    out.append(f"reference v4 (max-magnitude oriented): i+={ip} a+={ap:.5f}  i-={im} a-={am:.5f}  mu={margin(v):.5f}")
    out.append(f"tau = sigma/s4 = {tau:.5f};  median first-order sd = {np.median(sd_i):.5f};  "
               f"first-order sd at i+ {sd_i[ip]:.5f}, at i- {sd_i[im]:.5f}")
    out.append(f"handoff predictor sum_(j!=4) v_ji^2:  i+ {lk[ip]:.5f}  i- {lk[im]:.5f}")
    out.append(f"n+ = entries with v > a+ - tau: {int(np.sum(v > ap - tau))};  "
               f"n- = entries with v < -a- + tau: {int(np.sum(v < -am + tau))}")
    hdr = "stream  sd(v'i+)  sd(v'i-)  P(|i+|>|i-|)  P(argmax=i+)  P(argmax=i-)  P(argmax in -lobe)  agree"
    out.append(hdr)
    acc = []
    for sd in NOISE_SEEDS:
        rng = np.random.default_rng(sd)
        vp, vm, win, at_p, at_m, neg, agree = [], [], 0, 0, 0, 0, 0
        for _ in range(N):
            X = S.realisation(AMP, rng, SEED)
            _, _, Vt = np.linalg.svd(X, full_matrices=False)
            w = Vt[K] * np.sign(Vt[K] @ v)
            vp.append(w[ip]); vm.append(w[im])
            win += abs(w[ip]) > abs(w[im])
            j = int(np.argmax(np.abs(w)))
            at_p += j == ip; at_m += j == im; neg += v[j] < 0
            agree += (sign_maxabs(Vt[K]) * Vt[K] @ v) > 0
        r = (np.std(vp), np.std(vm), win / N, at_p / N, at_m / N, neg / N, agree / N)
        acc.append(r)
        out.append(f"{sd:4d}   {r[0]:8.5f}  {r[1]:8.5f}   {r[2]:6.3f}       {r[3]:6.3f}       {r[4]:6.3f}        {r[5]:6.3f}       {r[6]:6.3f}")
    m = np.mean(acc, axis=0)
    out.append(f"MEAN   {m[0]:8.5f}  {m[1]:8.5f}   {m[2]:6.3f}       {m[3]:6.3f}       {m[4]:6.3f}        {m[5]:6.3f}       {m[6]:6.3f}")
    out.append(f"argmax at i+ or i-: {100*(m[3]+m[4]):.1f}%;  negative lobe wins: {100*m[5]:.1f}%;  "
               f"agreement: {100*m[6]:.1f}%  (sum {100*(m[5]+m[6]):.1f}%)")
    txt = "\n".join(out)
    print(txt)
    open("log_b3.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
