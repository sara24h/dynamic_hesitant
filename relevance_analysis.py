import sys
from itertools import combinations
from math import factorial
import numpy as np
from scipy.stats import spearmanr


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
    order = np.argsort(-w, axis=1)
    keep = np.cumsum(np.take_along_axis(w, order, 1), 1) <= T
    keep[:, 0] = True
    m = np.zeros_like(w)
    np.put_along_axis(m, order, keep.astype(float), 1)
    m[H_avg > tau] = 1
    return m


def loo_contribution(wm, O, y):
    """Actual contribution: leave-one-out BCE under deployed HFDE weights.
    Positive = removing model increases loss (so model helped).
    Circular by construction (weights trained to reduce loss) — disclose."""
    n, N = O.shape
    loss_full = bce((wm * O).sum(1), y)
    contrib = np.zeros((n, N))
    for i in range(N):
        w_other = wm.copy()
        w_other[:, i] = 0.0
        denom = w_other.sum(1, keepdims=True)
        w_norm = np.where(denom > 1e-12, w_other / denom, 0.0)
        contrib[:, i] = bce((w_norm * O).sum(1), y) - loss_full
    return contrib


def spearman_perm(x, y, n_perm=2000, seed=0):
    """One-sided permutation test for H1: Spearman(x, y) > 0."""
    rho = spearmanr(x, y)[0]
    rng = np.random.default_rng(seed)
    null = np.array([spearmanr(x[rng.permutation(len(x))], y)[0]
                     for _ in range(n_perm)])
    p = (1 + (null >= rho).sum()) / (1 + n_perm)
    return float(rho), float(p)


def analyse(path, n_perm=2000, seed=0):
    d = np.load(path)
    O = d["O"].astype(float)
    h = d["h"].astype(float)
    y = d["y"].astype(float).ravel()

    raw = h @ softmax(d["alpha"].astype(float))
    w = softmax(raw)
    H_avg = h.var(axis=2).mean(axis=1)
    m = hfde_mask(w, H_avg, float(d["tau"]), float(d["T"]))
    wm = w * m / (w * m).sum(1, keepdims=True)

    n, N = O.shape
    res = {}

    # ---- Sanity check: accuracy must match training ----
    res["CHECK HFDE accuracy (must match your code)"] = float((((wm * O).sum(1) > 0) == y).mean())

    # ---- Contributions ----
    phi_uniform = shapley(O, y)            # non-circular reference
    phi_loo = loo_contribution(wm, O, y)    # actual (circular, disclosed)

    # ---- Evidence for the claim: h_1 vs contribution ----
    for i in range(N):
        for k in range(h.shape[2]):
            r, p = spearman_perm(h[:, i, k], phi_uniform[:, i], n_perm, seed + i*10 + k)
            res[f"M{i+1} h_{k+1} rho(Shapley_uniform)"] = r
            res[f"M{i+1} h_{k+1} p(Shapley_uniform)"] = p

        r, p = spearman_perm(h[:, i, 0], phi_loo[:, i], n_perm, seed + 100 + i)
        res[f"M{i+1} rho(h_1, LOO_actual)"] = r
        res[f"M{i+1} p(h_1, LOO_actual)"] = p

    # ---- BCE support ----
    rng = np.random.default_rng(seed + 200)
    bce_uniform = float(bce(O.mean(1), y).mean())
    bce_learned = float(bce((wm * O).sum(1), y).mean())
    bce_shuffled = np.array([
        bce((wm[rng.permutation(n)] * O).sum(1), y).mean()
        for _ in range(n_perm)
    ])
    res["BCE uniform weights"] = bce_uniform
    res["BCE learned (HFDE)"] = bce_learned
    res["BCE shuffled (HFDE)"] = float(bce_shuffled.mean())
    res["BCE permutation p"] = float(
        (1 + (bce_shuffled <= bce_learned).sum()) / (1 + n_perm)
    )

    return res


if __name__ == "__main__":
    runs = [analyse(p) for p in sys.argv[1:]]
    if not runs:
        sys.exit("Usage: python relevance_analysis.py file1.npz [file2.npz ...]")
    for key in runs[0]:
        v = np.array([r[key] for r in runs])
        is_p = ("p(" in key) or ("permutation p" in key)
        if is_p:
            print(f"{key:45s} max = {v.max():.4f}")
        else:
            print(f"{key:45s} {v.mean():+.4f} +/- {v.std():.4f}")
