"""
nir_analysis.py -- diagnostics for the NIR spiroorthoester system.

Two matrices from Spegazzini et al., Analyst 2008, 133, 1028-1035:
  D  ('Real', 206 x 351)  the reaction only          -- rank deficient
  M  ('MJ'  , 208 x 351)  D augmented with the two
                          pure reagent spectra       -- deficiency broken

Both are strictly non-negative, so the Perron-Frobenius hypothesis of the
manuscript is satisfied exactly.

Regression test: the singular values of D and M must match Table 2 of the
published paper.  NOTE the paper's text describes D as 50 x 201; the stored
matrix is 206 x 351 and it is the stored matrix that reproduces Table 2.

Writes nir_tableD.csv, nir_tableM.csv, nir_augmentation.csv, nir_matching.csv.

Components of D and M are matched by SUBSPACE OVERLAP, never by index.  See
subspace_match() below and the note in nir_augmentation.csv.
"""
import numpy as np, pandas as pd, scipy.io as sio
from scipy.optimize import linear_sum_assignment
from sign_diagnostics import svd_with_diagnostics, agreement, hf_null
from resolution import (resolution_table, blocks_from_gaps, blocks_from_ratio,
                        label_blocks, tolerance_sweep, noise_operator_norm,
                        sigma_mp, sigma_profile)

MAT = "calculo_sin_ss_variacionBlanchet.mat"   # <-- edit
WAVELENGTH_NM = np.arange(1100, 2501, 4)       # 1100-2500 nm, 4 nm step, 351 channels (espectros.mat);
                                               # the ONLY definition of the NIR axis: figure scripts import it
assert WAVELENGTH_NM.size == 351


def require_data(path):
    """Fail with an explicit message when an experimental data file is absent.
    The experimental datasets are not distributed with the code; they are
    available from the author on reasonable request (nicolas.spegazzini@vtt.fi).
    Every simulated result regenerates without them."""
    import os
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Experimental data file '{path}' not found in the working directory. "
            "The experimental datasets are not distributed with this repository; "
            "they are available from the author on reasonable request "
            "(nicolas.spegazzini@vtt.fi). Place the file next to the scripts and re-run. "
            "All simulated results (the simulated tables and Figure 2) regenerate without it.")
NK = 8
REL_TOL = 0.20        # legacy ratio heuristic, reported for comparison only
C_NOISE = 1.0         # a gap must exceed C * ||E||_2 to count as resolved
SIGMA_RANKS = (2, 3, 4, 5, 8, 12)   # truncations profiled; no value is adopted
# Tables are tabulated under the Marchenko-Pastur estimate, which is published,
# citable and validated on data of known noise level.  The channel-difference
# profile is printed alongside so the RANGE over which a result holds is
# visible.  sigma is not identifiable here to better than about a factor of two.

PUBLISHED = {                                   # Analyst 2008, Table 2
    "D": [100.3893, 4.7608, 0.3424, 0.1658, 0.1088],
    "M": [100.6812, 4.8530, 2.1014, 0.3721, 0.3173],
}


def load(path=MAT):
    """
    Return (D, M).  M must literally be D with two rows appended -- assert it
    directly rather than inferring it from a subspace identity downstream.
    """
    require_data(path)
    m = sio.loadmat(path)
    D, M = np.asarray(m["Real"], float), np.asarray(m["MJ"], float)
    assert D.shape[1] == M.shape[1], f"channel axes differ: {D.shape} {M.shape}"
    assert M.shape[0] == D.shape[0] + 2, f"M should be D plus 2 rows: {M.shape}"
    assert np.array_equal(M[:D.shape[0]], D), (
        "MJ[:206] is not Real -- the augmented matrix is not D with rows "
        "appended, so rowspace containment does not hold and every matched "
        "quantity below is invalid")
    for tag, A in (("D", D), ("M", M)):
        assert np.all(A >= 0), f"{tag} is not elementwise non-negative"
        check_irreducible(A, tag)
    return D, M


def check_irreducible(A, tag):
    """
    The Theory section requires X^T X to be irreducible, not merely non-negative.

    The Perron eigenvector is strictly positive and unique only under
    irreducibility; without it the leading singular vector may be non-negative
    but not strictly positive, and the determinacy argument fails.  The
    condition is equivalent to the graph of |X^T X| being connected.  It is
    asserted rather than assumed because it is a property of the data, and a
    future dataset with a dead channel would violate it silently.
    """
    def connected(G):
        n = G.shape[0]
        seen = np.zeros(n, bool)
        stack = [0]
        seen[0] = True
        while stack:                               # breadth-first, no SciPy needed
            j = stack.pop()
            nb = np.where(G[j] & ~seen)[0]
            seen[nb] = True
            stack.extend(nb.tolist())
        return int(seen.sum())

    # The Theory section states the condition as connectedness of the channel graph
    # TOGETHER WITH the absence of observations that are identically zero, and
    # applies the same argument to X X^T for u_1.  All three are asserted.
    zero_obs = int(np.sum(np.all(A == 0, axis=1)))
    assert zero_obs == 0, (
        f"{tag}: {zero_obs} observation(s) identically zero. The Theory section "
        "requires their absence; the Perron-Frobenius argument does not apply.")
    dead = int(np.sum(np.all(A == 0, axis=0)))
    G = np.abs(A.T @ A) > 0
    seen = connected(G)
    assert seen == G.shape[0], (
        f"{tag}: X^T X is reducible ({G.shape[0] - seen} channels "
        f"disconnected, {dead} identically zero). The Perron-Frobenius "
        "argument of the Theory section does not apply.")
    H = np.abs(A @ A.T) > 0
    seen_obs = connected(H)
    assert seen_obs == H.shape[0], (
        f"{tag}: X X^T is reducible ({H.shape[0] - seen_obs} observations "
        "disconnected); the argument of the Theory section for u_1 does not apply.")


def table(X, noise, nk=NK, C=C_NOISE):
    """
    Diagnostics for the leading nk components.  Returns (DataFrame, Vt, s, E).

    Every diagnostic is gated by `defined`.  mu, nu and pi are properties of an
    INDIVIDUAL vector; where a component is unresolved or below the noise floor
    that vector does not exist, and the diagnostic is reported as NaN rather
    than as a number that happens to be computable.
    """
    U, s, Vt, d = svd_with_diagnostics(X, nk)
    res, E = resolution_table(s, X.shape[0], X.shape[1], nk, noise=noise, C=C)
    ok = res["defined"].values
    mask = lambda a: np.where(ok, np.asarray(a, float), np.nan)
    # Orientations relative to maximum-magnitude (fixed +).  `maxabs_vs_corrected`
    # records agreement between the two conventions in use -- maximum-magnitude
    # and Bro corrected.  Bro as printed is excluded on purpose: it is the typo,
    # not a convention anyone intends.  State so in captions.
    agr = [agreement(d, i) if ok[i] else "undefined" for i in range(nk)]
    df = pd.DataFrame({
        "k": np.arange(1, nk + 1), "s": s[:nk],
        "gap_over_noise": res["gap_over_noise"],
        "s_over_noise": res["s_over_noise"],
        "above_noise": res["above_noise"], "resolved": res["resolved"],
        "defined": res["defined"],
        "nu": mask(d["nu"]), "mu": mask(d["mu"]),
        "pi1": mask(d["pi1"]), "pi2": mask(d["pi2"]),
        "pi_left": mask(d["pi_left"]), "pi_right": mask(d["pi_right"]),
        "mu_rec": mask(d["mu_rec"]),
        "hf_spec": mask(d["hf_spec"]), "hf_obs": mask(d["hf_obs"]),
        "bro_printed_rel": np.where(ok, d["bro_printed_rel"], np.nan),
        "bro_corrected_rel": np.where(ok, d["bro_corrected_rel"], np.nan),
        "maxabs_vs_corrected": agr,
    })
    return df, Vt, s, E


# --------------------------------------------------- subspace-overlap matching
# Blocking, the noise-scale estimate and the resolution flags live in
# resolution.py, shared with ftir_analysis.py so that every diagnostic table in
# the paper is gated by the same criterion.
def subspace_match(Vt_D, Vt_M, tD, tM, E_D, E_M, nk_D=NK, nk_M=NK, C=C_NOISE):
    """
    Match the decompositions of D and M by SUBSPACE OVERLAP between
    degeneracy blocks.

    Two things make index matching wrong, and they compound.  Augmentation
    inserts genuinely new directions, which reorder everything below them; and
    where singular values are nearly equal the individual vectors are not
    defined at all, only the subspace they span.  Comparing v_Dk with v_Mj one
    to one therefore compares quantities that in general do not exist.

    D and M share the 351-channel axis, so their RIGHT singular vectors lie in
    the same space.  Their observation modes (206 vs 208) do not and cannot be
    compared.

    Overlap is the squared Frobenius energy between block bases,

        E(A, B) = || V_A V_B^T ||_F^2 = sum_{k in A} sum_{j in B} <v_Dk, v_Mj>^2

    which is invariant under the arbitrary sign of any vector AND under any
    orthogonal rotation inside either block -- exactly the invariance the
    degeneracy demands.  E/dim(A) in [0, 1] is the mean energy per D direction.

    Returns
    -------
    comp   one row per D component, M side resolved to BLOCKS
    blk    block x block table, both sides resolved
    A_full full |<v_Dk, v_Mj>| matrix, for inspection
    bD, bM the block partitions
    """
    sD = np.asarray(tD.s, float)[:nk_D]
    sM = np.asarray(tM.s, float)[:nk_M]
    above_D = np.asarray(tD.above_noise, bool)[:nk_D]
    bD = blocks_from_gaps(sD, nk_D, E_D, C)
    bM = blocks_from_gaps(sM, nk_M, E_M, C)

    # Components at or below the numerical rank of D are arbitrary null-space
    # directions; every overlap involving them is meaningless and is reported
    # as undefined rather than as a small number.
    # A component participates in matching if it stands above the noise floor.
    # Being unresolved does NOT disqualify it -- that is what blocks are for --
    # but being below the noise floor does, and membership of a block must not
    # smuggle such a component back in.
    live = above_D

    A_full = np.abs(Vt_D[:nk_D] @ Vt_M.T)
    closure = (A_full ** 2).sum(axis=1)
    E = A_full[:, :nk_M] ** 2                       # nk_D x nk_M energies

    # ---- per D component, M side blocked ------------------------------------
    comp = []
    for k in range(nk_D):
        eB = np.array([E[k, B].sum() for B in bM])
        tot = eB.sum()
        b_best = int(np.argmax(eB))
        ok = bool(live[k]) and tot > 1e-10
        spread = float(tot ** 2 / np.sum(eB ** 2)) if ok else np.nan
        order = np.argsort(-eB)[:3]
        in_deg = len([B for B in bD if k in B][0]) > 1
        comp.append({
            "k_D": k + 1,
            "s_D": float(sD[k]),
            "D_block": label_blocks([[b for b in bD if k in b][0]], "D")[0],
            "D_degenerate": in_deg,
            "M_block_best": label_blocks([bM[b_best]], "M")[0] if ok else "-",
            "c_best": float(np.sqrt(eB[b_best])) if ok else np.nan,
            "defined": ok,
            "closure": float(closure[k]),
            "captured": float(np.sqrt(tot)) if ok else np.nan,
            "spread": spread,
            "top3_blocks": " ".join(
                f"{label_blocks([bM[b]], 'M')[0]}:{np.sqrt(eB[b]):.3f}" for b in order)
                if ok else "-",
            "mu_D": float(tD.mu[k]), "pi1_D": float(tD.pi1[k]), "pi2_D": float(tD.pi2[k]),
        })
    comp = pd.DataFrame(comp)

    # ---- block against block, both sides ------------------------------------
    G = np.array([[E[np.ix_(A, B)].sum() for B in bM] for A in bD])
    Gn = G / np.array([len(A) for A in bD])[:, None]      # mean energy per D dir
    row, col = linear_sum_assignment(-Gn)
    assign = dict(zip(row, col))

    blk = []
    for a, A in enumerate(bD):
        g = Gn[a]
        b_best = int(np.argmax(g))
        b_asg = int(assign.get(a, b_best))
        tot = g.sum()
        ok = bool(live[list(A)].any()) and tot > 1e-10
        spread = float(tot ** 2 / np.sum(g ** 2)) if ok else np.nan
        # principal cosines between the two block subspaces
        pc = np.linalg.svd(Vt_D[A] @ Vt_M[bM[b_asg]].T, compute_uv=False)
        blk.append({
            "D_block": label_blocks([A], "D")[0], "dim_D": len(A),
            "s_D": " ".join(f"{sD[k]:.4g}" for k in A),
            "M_block_best": label_blocks([bM[b_best]], "M")[0],
            "M_block_assign": label_blocks([bM[b_asg]], "M")[0] if ok else "-",
            "dim_M": len(bM[b_asg]),
            "s_M": " ".join(f"{sM[j]:.4g}" for j in bM[b_asg]),
            "defined": ok,
            "agree": bool(b_best == b_asg) if ok else False,
            "mean_energy": float(g[b_asg]) if ok else np.nan,
            "cos_principal": " ".join(f"{c:.3f}" for c in pc) if ok else "-",
            "captured": float(np.sqrt(min(tot, 1.0))) if ok else np.nan,
            "spread": spread,
            "mu_D": " ".join(f"{tD.mu[k]:.3f}" for k in A),
            "mu_M": " ".join(f"{tM.mu[j]:.3f}" for j in bM[b_asg]),
            "pi1_D": " ".join(f"{tD.pi1[k]:.3f}" for k in A),
            "pi1_M": " ".join(f"{tM.pi1[j]:.3f}" for j in bM[b_asg]),
            "pi2_D": " ".join(f"{tD.pi2[k]:.3f}" for k in A),
            "pi2_M": " ".join(f"{tM.pi2[j]:.3f}" for j in bM[b_asg]),
        })
    return comp, pd.DataFrame(blk), A_full, bD, bM
def main():
    D, M = load()
    for tag, X in (("D", D), ("M", M)):
        ok = np.allclose(np.linalg.svd(X, compute_uv=False)[:5],
                         PUBLISHED[tag], atol=5e-4)
        print(f"{tag}: {X.shape}  strictly non-negative {bool((X >= 0).all())}  "
              f"matches published Table 2: {ok}")
        assert ok, f"{tag} does not reproduce the published singular values"

    E_D = noise_operator_norm(sigma_mp(np.linalg.svd(D, compute_uv=False),
                                       *D.shape), *D.shape)
    E_M = noise_operator_norm(sigma_mp(np.linalg.svd(M, compute_uv=False),
                                       *M.shape), *M.shape)
    for tag, X in (("D", D), ("M", M)):
        print(f"\nsigma profile for {tag} (sigma not identifiable to better "
              "than ~2x):")
        print(sigma_profile(X, SIGMA_RANKS, NK).to_string(
            index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nTABULATED BELOW: Marchenko-Pastur, ||E||_D {E_D:.5g}  "
          f"||E||_M {E_M:.5g}")
    tD, VtD, sD_all, _ = table(D, E_D)
    tM, VtM, sM_all, _ = table(M, E_M)
    tD.to_csv("nir_tableD.csv", index=False)
    tM.to_csv("nir_tableM.csv", index=False)

    # Singular values are index-comparable because both sequences are ordered;
    # mu, pi1 and pi2 are NOT -- they belong to directions, which reorder under
    # augmentation.  They live in nir_matching.csv, paired by subspace overlap.
    aug = pd.DataFrame({"k": tD.k, "s_D": tD.s, "s_M": tM.s})
    aug.to_csv("nir_augmentation.csv", index=False)

    comp, blk, A_full, bD, bM = subspace_match(VtD, VtM, tD, tM, E_D, E_M)
    comp.to_csv("nir_matching.csv", index=False)
    blk.to_csv("nir_matching_blocks.csv", index=False)
    pd.DataFrame(A_full[:, :NK],
                 index=[f"D{k+1}" for k in range(NK)],
                 columns=[f"M{j+1}" for j in range(NK)]
                 ).to_csv("nir_overlap.csv")

    f = lambda v: f"{v:.3f}"
    print("\n--- D (reaction only, rank deficient) ---")
    print(tD.to_string(index=False, float_format=f))
    print("\n--- M (augmented with the two reagent spectra) ---")
    print(tM.to_string(index=False, float_format=f))
    print("\n--- singular values, index-aligned ---")
    print(aug.to_string(index=False, float_format=f))
    print("\n--- overlap |<v_Dk, v_Mj>| ---")
    print(pd.DataFrame(A_full[:, :NK],
                       index=[f"D{k+1}" for k in range(NK)],
                       columns=[f"M{j+1}" for j in range(NK)]
                       ).to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\n--- noise scale: ||E||_2  D {E_D:.4g}   M {E_M:.4g} ---")
    for tag, sv, E in (("D", sD_all, E_D), ("M", sM_all, E_M)):
        print(f"\n  partition sweep, {tag}")
        print(tolerance_sweep(sv, NK, tag, E=E).to_string(index=False))
    print("\n--- blocks used (noise gap, C = "
          f"{C_NOISE:g}) ---")
    print("  D:", " | ".join(label_blocks(bD, "D")))
    print("  M:", " | ".join(label_blocks(bM, "M")))
    print("\n--- D components, M side resolved to blocks ---")
    print(comp.to_string(index=False, float_format=f))
    print("\n--- block against block, both sides resolved ---")
    print(blk.to_string(index=False, float_format=f))
    amb = blk.loc[blk.defined & ~blk.agree, "D_block"].tolist()
    print(f"\nblock assignment ambiguous (argmax != one-to-one): {amb or 'none'}")
    deg = comp.loc[comp.D_degenerate, "k_D"].tolist()
    print(f"D components inside a degeneracy block, not individually "
          f"defined: {deg or 'none'}")
    print(f"\nhf white-noise null  n=206 {tuple(round(x,3) for x in hf_null(206,3000))}"
          f"   n=351 {tuple(round(x,3) for x in hf_null(351,3000))}")


if __name__ == "__main__":
    main()
