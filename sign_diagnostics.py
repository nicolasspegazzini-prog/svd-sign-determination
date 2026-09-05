"""
sign_diagnostics.py
===================
Diagnostics and conventions for the sign indeterminacy of the SVD.

Convention used throughout: X has shape (n_observations, n_channels), so the
SPECTRAL mode is carried by the RIGHT singular vectors (rows of Vt) and the
OBSERVATION mode by the LEFT singular vectors (columns of U).

THREE NAMED RULES -- the names are deliberate and must be used verbatim
----------------------------------------------------------------------
maximum-magnitude       element of largest |v_k| made positive.  The software
                        standard: scikit-learn svd_flip, MATLAB pca.
Bro as printed          Bro, Acar & Kolda, J. Chemom. 2008, 22, 135-140,
(one-sided)             Figure 3 as PRINTED.  Step 3 there reads
                        "if |s_left||s_right| < 0", which can never hold, so
                        the reconciliation never executes and the rule
                        degenerates to sign(s_right) alone.
Bro corrected           The same paper with its erratum applied
(two-sided)             (J. Chemom. 2008, 22, 424, DOI 10.1002/cem.1158):
                        "if s_left * s_right < 0", negate the smaller.

The two Bro rules and their diagnostics are imported from bro_two_sided.py,
which is the tested reference implementation.  They are NOT reimplemented
here.

Diagnostics
-----------
nu(v)               minority-sign fraction      -- invariant under a sign flip
margin(v)           amplitude margin  mu        -- for maximum-magnitude
pi_one_sided(...)   projection strength pi_1    -- for Bro as printed
mu_rec(...)         reconciliation margin       -- for Bro corrected when the
                    modes DISAGREE; the rule is a coin toss as mu_rec -> 0
pi_two_sided(...)   projection strength pi_2    -- for Bro corrected;
                    pi_2 = max(pi_left, pi_right) >= pi_1, with equality
                    whenever the right (spectral) mode is the stronger one.
hf(x)               high-frequency energy fraction -- structure measure

hf replaces lag-one autocorrelation, which cannot separate white noise from
systematic alternation.  For hf: ~0 smooth, ~1 white noise at ANY length
(median 1.00, verified 48-625), >1 alternating more than white noise.

Sign conventions (each returns +1 or -1, the sign to apply to v_k)
------------------------------------------------------------------
sign_maxabs(v)
sign_bro_printed(Vt, X, k)        one-sided, s_right only
sign_bro_corrected(U, Vt, X, k)   two-sided, erratum applied
sign_perron(v)                    leading component only

Author: Nicolas Spegazzini, VTT Technical Research Centre of Finland
License: MIT
"""
import numpy as np
import bro_two_sided as _bro

__all__ = ["nu", "margin", "pi_one_sided", "pi_two_sided", "pi_left", "pi_right",
           "modes_disagree", "mu_rec", "hf", "hf_null",
           "sign_maxabs", "sign_bro_printed", "sign_bro_corrected",
           "sign_perron", "svd_with_diagnostics", "agreement", "RULES"]

RULES = ("maximum-magnitude", "Bro as printed (one-sided)",
         "Bro corrected (two-sided)")


# ----------------------------------------------------------------- diagnostics
def nu(v):
    """Minority-sign fraction. Invariant under v -> -v."""
    v = np.asarray(v, float)
    return float(min((v < 0).mean(), (v > 0).mean()))


def margin(v):
    """Amplitude margin mu in [0, 1]. Small -> max-magnitude rule is fragile."""
    v = np.asarray(v, float)
    mx, mn = np.max(v), np.min(v)
    d = abs(mx) + abs(mn)
    return 0.0 if d == 0 else float(abs(abs(mx) - abs(mn)) / d)


def pi_one_sided(Vt, X, k):
    """Projection strength pi_1 in [0, 1] of component k under the ONE-SIDED
    rule (Bro as printed).  Uses s_right only.  Small -> that rule is fragile."""
    return float(_bro.pi_one_sided(np.asarray(Vt, float), np.asarray(X, float), k))


def pi_two_sided(U, Vt, X, k):
    """Projection strength pi_2 = max(pi_left, pi_right) in [0, 1] of component
    k under the TWO-SIDED rule (Bro corrected).  The reconciliation defers to
    the stronger mode, so the rule is fragile only when both are weak."""
    return float(_bro.pi_two_sided(np.asarray(U, float), np.asarray(Vt, float),
                                   np.asarray(X, float), k))


def pi_left(U, X, k):
    return float(_bro.pi_left(np.asarray(U, float), np.asarray(X, float), k))


def pi_right(Vt, X, k):
    return float(_bro.pi_right(np.asarray(Vt, float), np.asarray(X, float), k))


def modes_disagree(U, Vt, X, k):
    return _bro.modes_disagree(np.asarray(U, float), np.asarray(Vt, float),
                               np.asarray(X, float), k)


def mu_rec(U, Vt, X, k):
    """Reconciliation margin for Bro corrected; nan when the modes agree."""
    return float(_bro.mu_rec(np.asarray(U, float), np.asarray(Vt, float),
                             np.asarray(X, float), k))


def hf(x):
    """High-frequency energy fraction. 0 = smooth, 1 = white noise, >1 = alternating.

    hf(x) = sum((dx)^2) / (2 * sum((x - mean)^2))

    The white-noise expectation is 1.0 independently of vector length, so no
    length-dependent band is needed -- unlike lag-one autocorrelation.
    """
    x = np.asarray(x, float)
    x = x - x.mean()
    den = np.sum(x ** 2)
    return 0.0 if den == 0 else float(np.sum(np.diff(x) ** 2) / (2 * den))


def hf_null(n, n_draws=10000, seed=1):
    """Percentiles (2.5, 50, 97.5) of hf for white noise of length n."""
    rng = np.random.default_rng(seed)
    v = np.sort([hf(rng.standard_normal(n)) for _ in range(n_draws)])
    return tuple(float(v[int(q * n_draws)]) for q in (0.025, 0.5, 0.975))


# ----------------------------------------------------------------- conventions
def sign_maxabs(v):
    v = np.asarray(v, float)
    s = np.sign(v[np.argmax(np.abs(v))])
    return 1.0 if s == 0 else float(s)


def sign_bro_printed(Vt, X, k):
    """Bro as printed (one-sided): sign(s_right).  This is what Figure 3 of the
    2008 paper computes because its Step 3 condition can never be true."""
    return float(_bro.sign_one_sided(np.asarray(Vt, float), np.asarray(X, float), k))


def sign_bro_corrected(U, Vt, X, k):
    """Bro corrected (two-sided): erratum Step 3 applied.  Sign for v_k."""
    return float(_bro.sign_bro(np.asarray(U, float), np.asarray(Vt, float),
                               np.asarray(X, float), k))


def sign_perron(v):
    """Orientation with the majority of entries positive. Use for k = 1 only."""
    v = np.asarray(v, float)
    return 1.0 if (v > 0).mean() >= 0.5 else -1.0


# ----------------------------------------------------------------- convenience
def svd_with_diagnostics(X, n_components=None):
    """
    SVD plus per-component diagnostics and the orientation each rule assigns.

    Returns
    -------
    U, s, Vt : the decomposition, signs untouched
    diag     : dict of arrays --
               'nu', 'mu', 'pi1', 'pi2', 'pi_left', 'pi_right',
               'disagree' (1.0 if s_left*s_right < 0), 'mu_rec' (nan if agree),
               'hf_spec', 'hf_obs'
               'maxabs', 'bro_printed', 'bro_corrected'  (+1/-1)
               '*_rel'  each rule multiplied by 'maxabs', i.e. the orientation
                        RELATIVE to the maximum-magnitude convention, which is
                        the only sign-invariant quantity.
    X is observations x channels; the spectral mode is Vt.
    """
    X = np.asarray(X, float)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    k = len(s) if n_components is None else int(n_components)
    keys = ("nu", "mu", "pi1", "pi2", "pi_left", "pi_right", "disagree", "mu_rec",
            "hf_spec", "hf_obs", "maxabs", "bro_printed", "bro_corrected")
    d = {key: np.empty(k) for key in keys}
    for i in range(k):
        v = Vt[i]
        d["nu"][i] = nu(v)
        d["mu"][i] = margin(v)
        d["pi1"][i] = pi_one_sided(Vt, X, i)
        d["pi2"][i] = pi_two_sided(U, Vt, X, i)
        d["pi_left"][i] = pi_left(U, X, i)
        d["pi_right"][i] = pi_right(Vt, X, i)
        d["disagree"][i] = float(modes_disagree(U, Vt, X, i))
        d["mu_rec"][i] = mu_rec(U, Vt, X, i)
        d["hf_spec"][i] = hf(v)
        d["hf_obs"][i] = hf(U[:, i])
        d["maxabs"][i] = sign_maxabs(v)
        d["bro_printed"][i] = sign_bro_printed(Vt, X, i)
        d["bro_corrected"][i] = sign_bro_corrected(U, Vt, X, i)
    for r in ("bro_printed", "bro_corrected"):
        d[r + "_rel"] = d[r] * d["maxabs"]
    return U, s, Vt, d


def agreement(d, i):
    """
    Whether the two conventions IN USE, maximum-magnitude and Bro corrected,
    assign the same orientation to component i: 'agree' or 'disagree'.
    'Bro as printed' is deliberately EXCLUDED: it is the typo, not a
    convention anyone intends to apply; its disagreements are read from the
    bro_printed_rel column and reported separately.
    """
    return "agree" if int(d["bro_corrected_rel"][i]) == 1 else "disagree"


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    A = np.abs(rng.standard_normal((30, 120)))
    U, s, Vt, d = svd_with_diagnostics(A, 4)
    print("self-test on a non-negative random matrix")
    for i in range(4):
        print(f"  k={i+1}  nu={d['nu'][i]:.3f}  mu={d['mu'][i]:.3f}  "
              f"pi1={d['pi1'][i]:.3f}  pi2={d['pi2'][i]:.3f}  "
              f"maxabs={d['maxabs'][i]:+.0f}  printed={d['bro_printed'][i]:+.0f}  "
              f"corrected={d['bro_corrected'][i]:+.0f}  {agreement(d, i)}")
    print("  hf white-noise null, n=120:", tuple(round(x, 3) for x in hf_null(120, 2000)))
    assert d["nu"][0] < 0.05, "leading component should be near-unisign"
    assert abs(hf(rng.standard_normal(400)) - 1.0) < 0.25, "hf null must sit near 1"
    assert np.allclose(A, U @ np.diag(s) @ Vt), "reconstruction failed"
    assert np.all(d["pi2"] >= d["pi1"] - 1e-12), "pi2 must be >= pi1 by construction"
    assert np.allclose(d["pi2"], np.maximum(d["pi_left"], d["pi_right"]))
    assert np.all(np.isnan(d["mu_rec"]) == (d["disagree"] == 0)), "mu_rec defined iff disagree"
    # both denominators equal s_k^2
    for i in range(4):
        assert abs(np.sum((A.T @ U[:, i]) ** 2) - s[i] ** 2) < 1e-8 * s[i] ** 2
        assert abs(np.sum((A @ Vt[i]) ** 2) - s[i] ** 2) < 1e-8 * s[i] ** 2
    # sign-flip invariance: flipping v_k AND u_k must leave every diagnostic
    # and every relative orientation unchanged
    U2, Vt2 = U.copy(), Vt.copy(); U2[:, 1] *= -1; Vt2[1] *= -1
    assert abs(pi_one_sided(Vt2, A, 1) - d["pi1"][1]) < 1e-12
    assert abs(pi_two_sided(U2, Vt2, A, 1) - d["pi2"][1]) < 1e-12
    assert sign_bro_corrected(U2, Vt2, A, 1) * sign_maxabs(Vt2[1]) == d["bro_corrected_rel"][1]
    assert sign_bro_printed(Vt2, A, 1) * sign_maxabs(Vt2[1]) == d["bro_printed_rel"][1]
    print("  OK")
