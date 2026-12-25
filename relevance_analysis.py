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


# ============ NEW helper 1: within-class permutation ============
def within_class_perm_bce(weights, O, y, n_perm=2000, seed=0):
    """Permute weights WITHIN each class only.
    Tests whether the weights carry sample-specific information beyond the class label."""
    rng = np.random.default_rng(seed)
    real = float(bce((weights * O).sum(1), y).mean())
    null = np.empty(n_perm)
    for k in range(n_perm):
        w_perm = np.empty_like(weights)
        for c in np.unique(y):
            idx = np.where(y == c)[0]
            if len(idx) == 0:
                continue
            w_perm[idx] = weights[rng.permutation(idx)]
        null[k] = bce((w_perm * O).sum(1), y).mean()
    p = (1 + (null <= real).sum()) / (1 + n_perm)
    return real, float(null.mean()), float(p)


# ============ NEW helper 2: argmax agreement ============
def argmax_agreement(wm, phi):
    """For each sample, does argmax(final weight) match argmax(Shapley) over active models?"""
    hits, chances = [], []
    for i in range(len(phi)):
        idx = np.where(wm[i] > 1e-8)[0]
        if len(idx) < 2:
            continue
        top_w = idx[np.argmax(wm[i, idx])]
        top_phi = idx[np.argmax(phi[i, idx])]
        hits.append(top_w == top_phi)
        chances.append(1.0 / len(idx))
    if not hits:
        return 0.0, 0.0, 0
    return float(np.mean(hits)), float(np.mean(chances)), len(hits)


def argmax_perm_test(wm, phi, y, n_perm=2000, seed=0):
    """Within-class permutation test for argmax agreement."""
    rng = np.random.default_rng(seed)
    real, chance, n = argmax_agreement(wm, phi)
    null = np.empty(n_perm)
    for k in range(n_perm):
        w_perm = np.empty_like(wm)
        for c in np.unique(y):
            idx = np.where(y == c)[0]
            if len(idx) == 0:
                continue
            w_perm[idx] = wm[rng.permutation(idx)]
        null[k], _, _ = argmax_agreement(w_perm, phi)
    p = (1 + (null >= real).sum()) / (1 + n_perm)
    return real, chance, float(null.mean()), float(p), n
    
def loo_contribution(wm, O, y):
    """ACTUAL contribution: leave-one-out BCE change under deployed HFDE weights.
    Positive = model i reduced loss (removing it increases loss).
    Circular by design (weights trained to reduce loss) — disclose."""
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
    O, h, y = d["O"].astype(float), d["h"].astype(float), d["y"].astype(float).ravel()
    raw = h @ softmax(d["alpha"].astype(float))
    w = softmax(raw)
    H_avg = h.var(axis=2).mean(axis=1)
    m = hfde_mask(w, H_avg, float(d["tau"]), float(d["T"]))
    phi = shapley(O, y)
    n, N = O.shape
    res = {}

    wm = w * m / (w * m).sum(1, keepdims=True)
    res["CHECK HFDE accuracy (must match your code)"] = (((wm * O).sum(1) > 0) == y).mean()
        # ===== ACTUAL contribution (LOO) vs membership =====
    phi_loo = loo_contribution(wm, O, y)

    for i in range(N):
        r_loo, p_loo = spearman_perm(h[:, i, 0], phi_loo[:, i], n_perm, seed + i)
        r_uni, p_uni = spearman_perm(h[:, i, 0], phi[:, i], n_perm, seed + 100 + i)
        res[f"M{i+1} Spearman(h_1, LOO_actual)"] = r_loo
        res[f"M{i+1} p(h_1, LOO_actual)"] = p_loo
        res[f"M{i+1} Spearman(h_1, Shapley_uniform)"] = r_uni
        res[f"M{i+1} p(h_1, Shapley_uniform)"] = p_uni

        r_w, p_w = spearman_perm(wm[:, i], phi_loo[:, i], n_perm, seed + 200 + i)
        res[f"M{i+1} Spearman(w_final, LOO_actual)"] = r_w
        res[f"M{i+1} p(w_final, LOO_actual)"] = p_w

    # 1) within-model association: score vs contribution
    for i in range(N):
        res[f"M{i+1} score std"] = raw[:, i].std()
        res[f"M{i+1} Spearman(score, contribution)"] = spearmanr(raw[:, i], phi[:, i])[0]
        for c in (0, 1):
            k = y == c
            res[f"M{i+1} Spearman, class {c} only"] = spearmanr(raw[k, i], phi[k, i])[0]
        for name, idx in zip(("low", "mid", "high"), np.array_split(np.argsort(raw[:, i]), 3)):
            res[f"M{i+1} mean contribution, {name}-score third"] = phi[idx, i].mean()

    # 1b) every membership degree h_ik
    for i in range(N):
        for k in range(h.shape[2]):
            v = h[:, i, k]
            res[f"M{i+1} h_{k+1} std"] = v.std()
            res[f"M{i+1} h_{k+1} Spearman"] = spearmanr(v, phi[:, i])[0]
            for c in (0, 1):
                sel = y == c
                res[f"M{i+1} h_{k+1} Spearman, class {c} only"] = spearmanr(v[sel], phi[sel, i])[0]

    # 2) global permutation (existing — keeps sample-level but not within-class)
    rng = np.random.default_rng(seed)
    for tag, weights in (("all models", w), ("HFDE mask", wm)):
        real = bce((weights * O).sum(1), y).mean()
        null = np.array([bce((weights[rng.permutation(n)] * O).sum(1), y).mean()
                         for _ in range(n_perm)])
        res[f"BCE learned weights ({tag})"] = real
        res[f"BCE shuffled weights ({tag})"] = null.mean()
        res[f"permutation p-value ({tag})"] = (1 + (null <= real).sum()) / (1 + n_perm)
    res["BCE uniform weights"] = bce(O.mean(1), y).mean()

    # ============ NEW 3: within-class permutation ============
    for tag, weights in (("all models", w), ("HFDE mask", wm)):
        real, null_mean, p = within_class_perm_bce(weights, O, y, n_perm, seed + 100)
        res[f"within-class BCE learned ({tag})"] = real
        res[f"within-class BCE shuffled ({tag})"] = null_mean
        res[f"within-class p-value ({tag})"] = p

    # ============ NEW 4: argmax agreement ============
    acc, chance, null_mean, p, n_used = argmax_perm_test(wm, phi, y, n_perm, seed + 200)
    res["argmax agreement (wm vs phi)"] = acc
    res["argmax agreement chance"] = chance
    res["argmax agreement shuffled"] = null_mean
    res["argmax agreement p-value"] = p
    res["argmax n samples (>=2 active)"] = float(n_used)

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
