import sys
from itertools import combinations
from math import factorial
import numpy as np
from scipy.stats import spearmanr


# ======================== HELPERS ========================

def softmax(a, axis=-1):
    e = np.exp(a - a.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def bce(z, y):
    return np.logaddexp(0, z) - y * z


def shapley(O, y):
    """Non-circular reference: Shapley under uniform logit averaging.
    Independent of the learned weights."""
    n, N = O.shape
    loss = lambda S: bce(O[:, list(S)].mean(1) if S else np.zeros(n), y)
    phi = np.zeros((n, N))
    for i in range(N):
        others = [j for j in range(N) if j != i]
        for r in range(N):
            c = factorial(r) * factorial(N - r - 1) / factorial(N)
            for S in combinations(others, r):
                phi[:, i] += c * (loss(S) - loss(S + (i,)))
    return phi


def hfde_mask(w, H_avg, tau, T):
    """Reconstruct the HFDE binary mask (must match FuzzyHesitantEnsemble)."""
    order = np.argsort(-w, axis=1)
    keep = np.cumsum(np.take_along_axis(w, order, 1), 1) <= T
    keep[:, 0] = True
    m = np.zeros_like(w)
    np.put_along_axis(m, order, keep.astype(float), 1)
    m[H_avg > tau] = 1
    return m


# ======================== PERMUTATION TESTS ========================

def spearman_perm(x, y, n_perm=2000, seed=0):
    """One-sided permutation test H1: Spearman(x, y) > 0 (global)."""
    rho = spearmanr(x, y)[0]
    rng = np.random.default_rng(seed)
    null = np.array([spearmanr(x[rng.permutation(len(x))], y)[0]
                     for _ in range(n_perm)])
    p = (1 + (null >= rho).sum()) / (1 + n_perm)
    return float(rho), float(p)


def within_class_spearman_perm(x, y, cls, n_perm=2000, seed=0):
    """Permute x WITHIN each class; compute mean Spearman across classes.
    Controls for the class effect. H1: mean within-class Spearman > 0."""
    rng = np.random.default_rng(seed)

    def stat(xx):
        rhos = []
        for c in np.unique(cls):
            sel = cls == c
            if sel.sum() < 10:
                continue
            r = spearmanr(xx[sel], y[sel])[0]
            if np.isfinite(r):
                rhos.append(r)
        return float(np.mean(rhos)) if rhos else np.nan

    real = stat(x)
    null = np.empty(n_perm)
    for k in range(n_perm):
        x_perm = x.copy()
        for c in np.unique(cls):
            sel = np.where(cls == c)[0]
            if len(sel) == 0:
                continue
            x_perm[sel] = x[rng.permutation(sel)]
        null[k] = stat(x_perm)
    p = (1 + (null >= real).sum()) / (1 + n_perm)
    return float(real), float(p)


def within_class_bce_perm(weights, O, y, n_perm=2000, seed=0):
    """Permute weights WITHIN each class; compare BCE."""
    rng = np.random.default_rng(seed)
    real = float(bce((weights * O).sum(1), y).mean())
    null = np.empty(n_perm)
    for k in range(n_perm):
        w_perm = np.empty_like(weights)
        for c in np.unique(y):
            sel = np.where(y == c)[0]
            w_perm[sel] = weights[rng.permutation(sel)]
        null[k] = bce((w_perm * O).sum(1), y).mean()
    p = (1 + (null <= real).sum()) / (1 + n_perm)
    return real, float(null.mean()), float(p)


# ======================== MAIN ANALYSIS ========================

def analyse(path, n_perm=2000, seed=0):
    d = np.load(path)
    O = d["O"].astype(float)
    h = d["h"].astype(float)
    y = d["y"].astype(float).ravel()
    alpha = softmax(d["alpha"].astype(float))

    raw = h @ alpha                                     # w_i^raw (decision score)
    w = softmax(raw)                                    # w_i before mask
    H_avg = h.var(axis=2).mean(axis=1)
    m = hfde_mask(w, H_avg, float(d["tau"]), float(d["T"]))
    wm = w * m / (w * m).sum(1, keepdims=True)          # w_i final (decision weight)

    n, N = O.shape
    K = h.shape[2]
    res = {}

    # ---- Sanity check ----
    res["CHECK HFDE accuracy (must match your code)"] = float(
        (((wm * O).sum(1) > 0) == y).mean()
    )

    # ---- Non-circular primary metric ----
    phi = shapley(O, y)

    # ==================================================
    # A) Decision quantity w_i vs contribution  [PRIMARY]
    # ==================================================
    for i in range(N):
        # w_raw (before softmax)
        r, p = spearman_perm(raw[:, i], phi[:, i], n_perm, seed + i)
        res[f"M{i+1} w_raw  rho(Shapley) [overall]"] = r
        res[f"M{i+1} w_raw  p(Shapley)   [overall]"] = p

        # w_final (after softmax + mask) — overall
        r, p = spearman_perm(wm[:, i], phi[:, i], n_perm, seed + 50 + i)
        res[f"M{i+1} w_final rho(Shapley) [overall]"] = r
        res[f"M{i+1} w_final p(Shapley)   [overall]"] = p

        # w_final — within-class (controls for class effect)
        r, p = within_class_spearman_perm(wm[:, i], phi[:, i], y,
                                          n_perm, seed + 100 + i)
        res[f"M{i+1} w_final rho(Shapley) [within-class]"] = r
        res[f"M{i+1} w_final p(Shapley)   [within-class]"] = p

    # ==================================================
    # B) Individual h_ik vs contribution  [SUPPLEMENTARY]
    # ==================================================
    for i in range(N):
        for k in range(K):
            r, p = spearman_perm(h[:, i, k], phi[:, i], n_perm,
                                 seed + 200 + i * 10 + k)
            res[f"M{i+1} h_{k+1} rho(Shapley) [overall]"] = r
            res[f"M{i+1} h_{k+1} p(Shapley)   [overall]"] = p

            r, p = within_class_spearman_perm(h[:, i, k], phi[:, i], y,
                                              n_perm, seed + 400 + i * 10 + k)
            res[f"M{i+1} h_{k+1} rho(Shapley) [within-class]"] = r
            res[f"M{i+1} h_{k+1} p(Shapley)   [within-class]"] = p

    # ==================================================
    # C) BCE: global + within-class
    # ==================================================
    rng = np.random.default_rng(seed + 600)
    bce_uniform = float(bce(O.mean(1), y).mean())
    bce_learned = float(bce((wm * O).sum(1), y).mean())
    bce_shuffled = np.array([
        bce((wm[rng.permutation(n)] * O).sum(1), y).mean()
        for _ in range(n_perm)
    ])
    res["BCE uniform weights"] = bce_uniform
    res["BCE learned (HFDE)"] = bce_learned
    res["BCE shuffled (HFDE) [global]"] = float(bce_shuffled.mean())
    res["BCE p (global)"] = float(
        (1 + (bce_shuffled <= bce_learned).sum()) / (1 + n_perm)
    )

    real, null_mean, p = within_class_bce_perm(wm, O, y, n_perm, seed + 700)
    res["BCE shuffled (HFDE) [within-class]"] = null_mean
    res["BCE p (within-class)"] = p

    return res


# ======================== CLI ========================

if __name__ == "__main__":
    runs = [analyse(p) for p in sys.argv[1:]]
    if not runs:
        sys.exit("Usage: python relevance_analysis.py file1.npz [file2.npz ...]")
    print("\n=== SUMMARY (mean +/- std across runs; max for p-values) ===")
    for key in runs[0]:
        v = np.array([r[key] for r in runs], dtype=float)
        finite = v[np.isfinite(v)]
        if finite.size == 0:
            continue
        is_p = ("p(" in key) or ("p (" in key) or ("permutation p" in key)
        if is_p:
            print(f"{key:55s} max = {finite.max():.4f}")
        else:
            print(f"{key:55s} {finite.mean():+.4f} +/- {finite.std():.4f}")
