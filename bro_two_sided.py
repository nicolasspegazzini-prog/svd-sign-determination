"""
bro_two_sided.py -- Bro, Acar & Kolda's sign convention as PUBLISHED, including
the erratum (J. Chemom. 2008, 22, 424; DOI 10.1002/cem.1158).

The algorithm is TWO-SIDED.  Signed squared projections are formed for both
modes, and where they disagree the erratum's Step 3 negates whichever has the
SMALLER magnitude, so the two modes are reconciled before the sign is applied:

    s_left  = sum_j sign(u_k' X_j) (u_k' X_j)^2       X_j = columns
    s_right = sum_i sign(v_k' X^i) (v_k' X^i)^2       X^i = rows

    if s_left * s_right < 0:
        if |s_left| < |s_right|:  s_left  = -s_left
        else:                     s_right = -s_right
    u_k <- sign(s_left) u_k ;  v_k <- sign(s_right) v_k

Steps 1-2 of Bro's Figure 3 (J. Chemom. 2008, 22, 135-140) define s_left over
the columns of Y and s_right over the transposed rows of Y, with Y the matrix
deflated of every other retained component.  For an orthogonal SVD the
deflation is a no-op (u_k^T u_m = 0 for m != k; verified to 3e-15 on the FTIR
matrix), so the forms above, computed on X directly, are exact.  Checked
against the published figure on 24 Aug 2026.

A ONE-SIDED reduction using s_right alone is also provided.  It is NOT Bro's
rule: it omits the reconciliation, which is the step that protects the
convention when one mode's projections cancel.
"""
import numpy as np

def s_left(U, X, k):
    p = X.T @ U[:, k]
    return float(np.sum(np.sign(p) * p ** 2)), p

def s_right(Vt, X, k):
    p = X @ Vt[k]
    return float(np.sum(np.sign(p) * p ** 2)), p

def strength(s, p):
    d = np.sum(p ** 2)
    return 0.0 if d == 0 else abs(s) / d

def sign_bro(U, Vt, X, k):
    """Erratum-corrected two-sided rule. Returns the sign applied to v_k."""
    sl, _ = s_left(U, X, k)
    sr, _ = s_right(Vt, X, k)
    if sl * sr < 0:
        if abs(sl) < abs(sr):
            sl = -sl
        else:
            sr = -sr
    return 1.0 if sr == 0 else float(np.sign(sr))

def sign_one_sided(Vt, X, k):
    """s_right alone. A reduction, not Bro's published rule."""
    sr, _ = s_right(Vt, X, k)
    return 1.0 if sr == 0 else float(np.sign(sr))

def pi_two_sided(U, Vt, X, k):
    """
    Diagnostic for the two-sided rule.

    The reconciliation defers to whichever mode projects more consistently, so
    the rule is unreliable only when BOTH modes are weak.  The governing
    quantity is therefore the larger of the two normalised strengths.
    """
    sl, pl = s_left(U, X, k)
    sr, pr = s_right(Vt, X, k)
    return max(strength(sl, pl), strength(sr, pr))

def pi_one_sided(Vt, X, k):
    sr, pr = s_right(Vt, X, k)
    return strength(sr, pr)


# ---- names used from the Results section onward; the originals stay as aliases
sign_bro_corrected = sign_bro          # erratum-corrected, two-sided
sign_bro_printed = sign_one_sided      # 2008 Figure 3 as printed: degenerate


# ---- reconciliation margin (ruling of 24 Aug 2026) --------------------------
def pi_left(U, X, k):
    sl, pl = s_left(U, X, k)
    return strength(sl, pl)


def pi_right(Vt, X, k):
    sr, pr = s_right(Vt, X, k)
    return strength(sr, pr)


def modes_disagree(U, Vt, X, k):
    """True iff s_left * s_right < 0, i.e. the erratum's Step 3 executes."""
    return bool(s_left(U, X, k)[0] * s_right(Vt, X, k)[0] < 0)


def mu_rec(U, Vt, X, k):
    """
    Reconciliation margin  mu_rec = |pi_left - pi_right| / (pi_left + pi_right).

    Evaluated ONLY when the modes disagree in sign; nan otherwise.  Both
    projection denominators equal s_k^2 exactly (X v_k = s_k u_k and
    X^T u_k = s_k v_k), so comparing |s_left| with |s_right| is the same as
    comparing pi_left with pi_right, and "negate the smaller" is a
    maximum-magnitude choice between two numbers.  Like the maximum-magnitude
    rule on a vector (margin mu), it becomes a coin toss as mu_rec -> 0.
    """
    if not modes_disagree(U, Vt, X, k):
        return float("nan")
    a, b = pi_left(U, X, k), pi_right(Vt, X, k)
    return float("nan") if a + b == 0 else abs(a - b) / (a + b)
