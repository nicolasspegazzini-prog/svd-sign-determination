"""
resolution.py -- when is a singular vector individually defined?

A diagnostic computed on v_k is meaningful only if v_k exists as an individual
direction.  Two conditions must hold, and they are different questions:

  above_noise   s_k stands above the noise floor at all.  Below it the vector
                is an arbitrary direction in a numerical null space.
  resolved      s_k is separated from its NEIGHBOURS by more than the
                perturbation the noise induces.  Inside a near-degenerate
                cluster any orthogonal rotation is an equally valid
                decomposition, so no individual vector is defined -- only the
                subspace the cluster spans.

  defined = above_noise AND resolved

The criterion for `resolved` is the Wedin / Davis-Kahan bound: the rotation of a
singular subspace under a perturbation E is controlled by ||E||_2 / gap, where
gap is the separation of the component from the rest of the spectrum.  What
matters is therefore the gap MEASURED IN UNITS OF THE NOISE, not a fixed ratio
s_{k+1}/s_k.  A ratio of 0.83 between two components far above the noise floor
means something entirely different from the same ratio between two components
sitting inside it.

NOISE SCALE -- THERE IS NO DEFAULT, AND THERE MUST NOT BE ONE
------------------------------------------------------------
||E||_2 ~ sigma (sqrt(n) + sqrt(m)), so everything above depends on sigma.  Two
estimators are provided and NEITHER is a default:

  sigma_mp(s, n, m)        Marchenko-Pastur median rule (Gavish & Donoho 2014).
                           Assumes iid entries.  Known to fail when the noise is
                           correlated or heteroskedastic (Veraart et al. 2016 and
                           the diffusion-MRI literature that follows it).  On
                           smooth spectra it can underestimate sigma severalfold:
                           measured here at 3.5-6.2x on 206x351 NIR data, while
                           agreeing to within 1.04x on 49x625 FTIR data.

  sigma_channel_diff(X, r) Standard deviation of channel-to-channel differences
                           of the rank-r residual, divided by sqrt(2).  Assumes
                           the noise is white ACROSS CHANNELS while the signal is
                           smooth.  That assumption also fails if the noise is
                           strongly correlated between adjacent channels.

Neither is ground truth.  Use compare_sigma() and report results under both.
resolution_table() requires sigma explicitly; passing None raises.

Author: Nicolas Spegazzini, VTT Technical Research Centre of Finland
License: MIT
"""
import numpy as np
import pandas as pd

__all__ = ["mp_median", "sigma_mp", "sigma_channel_diff", "sigma_profile",
           "compare_sigma",
           "noise_operator_norm", "gap_profile",
           "resolution_table", "blocks_from_gaps", "blocks_from_ratio",
           "label_blocks", "tolerance_sweep"]


# ------------------------------------------------------------------ noise scale
def mp_median(beta, n_grid=200_000):
    """Median of the Marchenko-Pastur distribution with aspect ratio beta<=1."""
    beta = float(beta)
    a, b = (1 - np.sqrt(beta)) ** 2, (1 + np.sqrt(beta)) ** 2
    edges = np.linspace(a, b, n_grid + 1)
    t = 0.5 * (edges[:-1] + edges[1:])        # midpoints: beta = 1 puts a at 0,
    dens = (np.sqrt(np.clip((b - t) * (t - a), 0, None))   # where the density has
            / (2 * np.pi * beta * t))                      # an integrable pole
    cdf = np.cumsum(dens)
    cdf /= cdf[-1]
    return float(np.interp(0.5, cdf, t))


def sigma_mp(s, n, m):
    """
    Marchenko-Pastur median estimate of the per-entry noise standard deviation.

    Noise singular values scale as sigma * sqrt(N) * sqrt(lambda_MP) with
    N = max(n, m), so sigma = s_median / sqrt(N * mu_beta).

    ASSUMES IID ENTRIES.  Underestimates sigma when the noise is correlated
    across channels, which is the usual situation for smooth spectra.
    """
    s = np.asarray(s, float)
    N, M = max(n, m), min(n, m)
    return float(np.median(s) / np.sqrt(N * mp_median(M / N)))


def sigma_channel_diff(X, rank, dof_correct=True):
    """
    Estimate sigma from channel-to-channel differences of the rank-r residual.

    ASSUMES the noise is white across channels while the signal is smooth.  This
    is a different assumption from sigma_mp, not a weaker one; it fails in the
    opposite direction if adjacent-channel noise is strongly correlated.

    The estimate is biased in BOTH directions by the choice of r:
      r too small  residual still contains signal        -> sigma too LARGE
      r too large  truncation removes real row space     -> sigma too SMALL
    The second bias is partly a degrees-of-freedom effect, since the rank-r
    residual carries (n-r)(m-r) rather than nm degrees of freedom; dof_correct
    multiplies by sqrt(nm / ((n-r)(m-r))).  That correction is small (1.10 at
    r/n = 0.16) and does NOT remove the decline, which is why r << n is a
    requirement rather than a recommendation.  Use sigma_profile() to see the
    dependence before choosing anything.
    """
    X = np.asarray(X, float)
    n, m = X.shape
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    r = int(rank)
    Res = X - (U[:, :r] * s[:r]) @ Vt[:r]
    sig = float(np.std(np.diff(Res, axis=1)) / np.sqrt(2))
    if dof_correct:
        sig *= float(np.sqrt(n * m / ((n - r) * (m - r))))
    return sig


def sigma_profile(X, ranks, nk=8, C=1.0):
    """
    Dependence of sigma, ||E||_2 and the defined set on the truncation rank.

    There is no plateau to look for -- on both datasets analysed here the
    profile declines monotonically.  The purpose is to expose the RANGE over
    which a conclusion holds, not to select a value.
    """
    X = np.asarray(X, float)
    n, m = X.shape
    s = np.linalg.svd(X, compute_uv=False)
    mp = sigma_mp(s, n, m)
    rows = [{"estimator": "Marchenko-Pastur", "r": None, "r_over_n": None,
             "sigma": mp, "ratio_to_mp": 1.0,
             "E": noise_operator_norm(mp, n, m),
             "defined": resolution_table(s, n, m, nk,
                                         noise=noise_operator_norm(mp, n, m),
                                         C=C)[0].query("defined").k.tolist()}]
    for r in ranks:
        sg = sigma_channel_diff(X, r)
        E = noise_operator_norm(sg, n, m)
        rows.append({"estimator": "channel-difference", "r": r,
                     "r_over_n": r / n, "sigma": sg, "ratio_to_mp": sg / mp,
                     "E": E,
                     "defined": resolution_table(s, n, m, nk, noise=E,
                                                 C=C)[0].query("defined").k.tolist()})
    return pd.DataFrame(rows)


def compare_sigma(X, rank, warn_factor=2.0, verbose=True):
    """
    Evaluate both estimators and warn when they disagree.

    Returns (sigma_mp, sigma_channel_diff, ratio).  A ratio beyond warn_factor
    means the two assumptions give materially different answers and results MUST
    be reported under both.
    """
    X = np.asarray(X, float)
    n, m = X.shape
    s = np.linalg.svd(X, compute_uv=False)
    a = sigma_mp(s, n, m)
    b = sigma_channel_diff(X, rank)
    ratio = b / a if a > 0 else np.inf
    if verbose:
        print(f"  sigma_mp {a:.4e}   sigma_channel_diff(rank={rank}) {b:.4e}   "
              f"ratio {ratio:.2f}x")
        if not (1 / warn_factor <= ratio <= warn_factor):
            print(f"  WARNING: estimators disagree by more than {warn_factor:g}x. "
                  "The iid assumption behind sigma_mp is probably violated. "
                  "Report results under BOTH estimators.")
    return a, b, ratio


def noise_operator_norm(sigma, n, m):
    """||E||_2 for a noise matrix of scale sigma: sigma (sqrt(n) + sqrt(m))."""
    return float(float(sigma) * (np.sqrt(n) + np.sqrt(m)))


# ------------------------------------------------------------------ resolution
def gap_profile(s, nk):
    """Separation of each component from its nearer neighbour."""
    s = np.asarray(s, float)
    lo = np.empty(nk)          # gap to the component above (larger s)
    hi = np.empty(nk)          # gap to the component below (smaller s)
    for k in range(nk):
        lo[k] = np.inf if k == 0 else s[k - 1] - s[k]
        hi[k] = (s[k] - s[k + 1]) if k + 1 < len(s) else np.inf
    return lo, hi, np.minimum(lo, hi)


def resolution_table(s, n, m, nk, noise, C=1.0):
    """
    Per-component resolution flags.

    C is the number of noise operator norms a gap must exceed before the two
    components either side of it count as separately resolved.  C = 1 is the
    plain Wedin condition; report a sweep rather than a single value.
    """
    if noise is None:
        raise ValueError(
            "noise (||E||_2) is required and has no default. Estimate it with "
            "compare_sigma() and noise_operator_norm(), and report results "
            "under both estimators when they disagree.")
    s = np.asarray(s, float)
    E = float(noise)
    lo, hi, gap = gap_profile(s, nk)
    above = s[:nk] > E
    resolved = gap > C * E
    return pd.DataFrame({
        "k": np.arange(1, nk + 1),
        "s": s[:nk],
        "gap_lo": lo, "gap_hi": hi, "gap": gap,
        "gap_over_noise": gap / E,
        "s_over_noise": s[:nk] / E,
        "above_noise": above,
        "resolved": resolved,
        "defined": above & resolved,
    }), E


# ---------------------------------------------------------------------- blocks
def blocks_from_gaps(s, nk, E, C=1.0):
    """Merge consecutive components whose gap is below C * ||E||_2."""
    s = np.asarray(s, float)
    blocks = [[0]]
    for k in range(1, nk):
        if (s[k - 1] - s[k]) <= C * E:
            blocks[-1].append(k)
        else:
            blocks.append([k])
    return blocks


def blocks_from_ratio(s, nk, rel_tol=0.20):
    """Legacy heuristic: merge when singular values are within rel_tol."""
    s = np.asarray(s, float)
    blocks = [[0]]
    for k in range(1, nk):
        hi, lo = max(s[k], s[k - 1]), min(s[k], s[k - 1])
        if hi > 0 and (hi - lo) / hi <= rel_tol:
            blocks[-1].append(k)
        else:
            blocks.append([k])
    return blocks


def label_blocks(blocks, tag):
    return [f"{tag}{b[0]+1}" if len(b) == 1 else f"{tag}{b[0]+1}-{tag}{b[-1]+1}"
            for b in blocks]


def tolerance_sweep(s, nk, tag, n=None, m=None, E=None,
                    rel_tols=(0.10, 0.20, 0.30), Cs=(0.5, 1.0, 2.0)):
    """Partition under both criteria across a range of settings."""
    rows = []
    for r in rel_tols:
        rows.append({"criterion": "ratio", "setting": f"rel_tol={r:.2f}",
                     "partition": " | ".join(
                         label_blocks(blocks_from_ratio(s, nk, r), tag))})
    if E is not None:
        for C in Cs:
            rows.append({"criterion": "noise gap", "setting": f"C={C:g}",
                         "partition": " | ".join(
                             label_blocks(blocks_from_gaps(s, nk, E, C), tag))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- self-test
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("noise estimator, pure Gaussian noise of known sigma")
    ok = True
    for (n, m) in ((49, 625), (206, 351), (300, 300), (60, 256)):
        for sig in (0.01, 0.5, 3.0):
            s = np.linalg.svd(sig * rng.standard_normal((n, m)),
                              compute_uv=False)
            est = sigma_mp(s, n, m)
            rel = abs(est - sig) / sig
            ok &= rel < 0.05
            print(f"  {n}x{m}  sigma {sig:<5} est {est:.4f}  rel err {rel:.3%}")
            # largest noise singular value vs predicted operator norm
            pred = noise_operator_norm(est, n, m)
            print(f"        s_max {s[0]:.4f}  predicted ||E|| {pred:.4f}  "
                  f"ratio {s[0]/pred:.3f}")
    assert ok, "sigma estimator is biased by more than 5%"
    try:
        resolution_table(np.array([3., 2., 1.]), 10, 20, 3, None)
        raise SystemExit("resolution_table must refuse a missing sigma")
    except ValueError:
        print("  resolution_table correctly refuses a missing sigma")
    print("  OK")
