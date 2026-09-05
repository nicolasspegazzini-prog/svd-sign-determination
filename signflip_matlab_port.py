"""
Literal Python transcription of the two-way (PCA) branch of sign_flip.m,
(c) 2007 R. Bro, E. Acar, T.G. Kolda, MATLAB Central File Exchange entry 22118
(also distributed at github.com/ucph-chemometrics/Signflip; 'Modification 2012'
normalisation; handle_oddnumbers reconciliation).  Included as verification
material only and used in no table of the paper; it remains subject to the
terms of its original distribution (see LICENSE).
Called as documented for an SVD:  loads{1} = U*S,  loads{2} = V.
"""
import numpy as np

def _subtract_otherfactors(X, loads, mode, f):
    A, Bm = loads
    keep = [j for j in range(A.shape[1]) if j != f]
    M = A[:, keep] @ Bm[:, keep].T
    R = X - M
    return R if mode == 0 else R.T          # mode-first unfolding

def _handle_oddnumbers(Bcon):
    sgns = np.sign(Bcon)
    idx = int(np.argmin(np.abs(Bcon)))
    if Bcon[idx] < 0:
        sgns[idx] = -sgns[idx]
    elif Bcon[idx] > 0 and np.sum(Bcon < 0) > 0:
        sgns[idx] = -sgns[idx]
    return sgns

def sign_flip_pca(loads, X):
    """returns S (2 x F) and sgns (2 x F) exactly as sign_flip.m computes them"""
    F = loads[0].shape[1]
    S = np.zeros((2, F))
    for m in range(2):
        for f in range(F):
            a = loads[m][:, f].copy()
            a = a / (a @ a)                     # a = a/(a'*a)
            x = _subtract_otherfactors(X, loads, m, f)
            s = x.T @ a                          # a' x(:,i) for each column
            s = s / np.sqrt(len(a))              # 'Correcting for number of vectors'
            s = np.sign(s) * s ** 2
            S[m, f] = np.mean(s)                 # mean rather than sum
    sgns = np.sign(S)
    for f in range(F):
        if np.sum(sgns[:, f] == -1) % 2 == 1:    # odd number of negatives
            sgns[:, f] = _handle_oddnumbers(S[:, f])
    return S, sgns

def sign_flip_v(X, K):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    loads = [U[:, :K] * s[:K], Vt[:K].T]
    S, sg = sign_flip_pca(loads, X)
    return sg[1], sg[0], S, U, s, Vt           # sign applied to v_k, to u_k
