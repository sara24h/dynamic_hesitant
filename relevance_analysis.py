
import sys
from itertools import combinations
from math import factorial
import numpy as np
from scipy.stats import spearmanr

def softmax(a, axis=-1):
    e = np.exp(a - a.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)

def bce(z, y):                      # per-sample BCE from logits
    return np.logaddexp(0, z) - y * z

def shapley(O, y):
    """Loss reduction due to each model, per sample. Uses UNIFORM logit averaging,
    so it does not depend on the learned weights (no circularity)."""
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

def analyse(path, n_perm=2000, seed=0):
    d = np.load(path)
    O, h, y = d["O"].astype(float), d["h"].astype(float), d["y"].astype(float).ravel()
    raw = h @ softmax(d["alpha"].astype(float))        # membership-based score
    w = softmax(raw)
    H_avg = h.var(axis=2).mean(axis=1)
    m = hfde_mask(w, H_avg, float(d["tau"]), float(d["T"]))
    phi = shapley(O, y)
    n, N = O.shape
    res = {}

    wm = w * m / (w * m).sum(1, keepdims=True)
    res["CHECK HFDE accuracy (must match your code)"] = (((wm * O).sum(1) > 0) == y).mean()

    # 1) within-model association: score vs contribution
    for i in range(N):
        res[f"M{i+1} score std"] = raw[:, i].std()
        res[f"M{i+1} Spearman(score, contribution)"] = spearmanr(raw[:, i], phi[:, i])[0]
        for c in (0, 1):
            k = y == c
            res[f"M{i+1} Spearman, class {c} only"] = spearmanr(raw[k, i], phi[k, i])[0]
        for name, idx in zip(("low", "mid", "high"), np.array_split(np.argsort(raw[:, i]), 3)):
            res[f"M{i+1} mean contribution, {name}-score third"] = phi[idx, i].mean()

    # 1b) the same test directly on every membership degree h_ik
    for i in range(N):
        for k in range(h.shape[2]):
            v = h[:, i, k]
            res[f"M{i+1} h_{k+1} std"] = v.std()
            res[f"M{i+1} h_{k+1} Spearman"] = spearmanr(v, phi[:, i])[0]
            for c in (0, 1):
                sel = y == c
                res[f"M{i+1} h_{k+1} Spearman, class {c} only"] = spearmanr(v[sel], phi[sel, i])[0]

    # 2) intervention: same models, same weight values, input-weight link destroyed
    rng = np.random.default_rng(seed)
    for tag, weights in (("all models", w), ("HFDE mask", wm)):
        real = bce((weights * O).sum(1), y).mean()
        null = np.array([bce((weights[rng.permutation(n)] * O).sum(1), y).mean()
                         for _ in range(n_perm)])
        res[f"BCE learned weights ({tag})"] = real
        res[f"BCE shuffled weights ({tag})"] = null.mean()
        res[f"permutation p-value ({tag})"] = (1 + (null <= real).sum()) / (1 + n_perm)
    res["BCE uniform weights"] = bce(O.mean(1), y).mean()
    return res

if __name__ == "__main__":
    runs = [analyse(p) for p in sys.argv[1:]]
    if not runs:
        sys.exit(__doc__)
    for key in runs[0]:
        v = np.array([r[key] for r in runs])
        if "p-value" in key:
            print(f"{key:48s} max over seeds = {v.max():.4f}")
        else:
            print(f"{key:48s} {v.mean():.4f} +/- {v.std():.4f}")
