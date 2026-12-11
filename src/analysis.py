"""Day-1 analysis helpers: popularity-confound regression (H1), shuffled-history control, KNN unexpectedness, Pareto front."""
import numpy as np, torch, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def percentile_rank(R, mask, rows, items):
    """Within-user percentile (0=worst,1=best) of R[row,item] among that user's eligible items, plus the item itself."""
    out = np.empty(len(rows))
    for k, (r, i) in enumerate(zip(rows, items)):
        v = R[r][mask[r]]; out[k] = (v < R[r, i]).mean() if len(v) else np.nan
    return out

def logit_cluster(X, y, groups, names, nb=500, seed=0):
    """Standardised logistic regression (near-unpenalised) with user-cluster bootstrap 95% CIs and in-sample AUROC."""
    X = np.asarray(X, float); X = (X - np.nanmean(X, 0)) / (np.nanstd(X, 0) + 1e-12); X = np.nan_to_num(X)
    import warnings; warnings.filterwarnings("ignore", category=FutureWarning)   # sklearn>=1.10 renames C (still valid on older Colab sklearn)
    fit = lambda X_, y_: LogisticRegression(C=1e4, max_iter=2000).fit(X_, y_)
    m = fit(X, y); ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}; rng = np.random.RandomState(seed); B = []
    for _ in range(nb):
        s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if y[s].min() == y[s].max(): continue
        B.append(fit(X[s], y[s]).coef_[0])
    B = np.array(B)
    return {n: dict(coef=float(m.coef_[0][j]), ci=[float(np.percentile(B[:, j], 2.5)), float(np.percentile(B[:, j], 97.5))])
            for j, n in enumerate(names)} | dict(auroc=float(roc_auc_score(y, m.decision_function(X))), n=int(len(y)))

def derangement(users, seed=0):
    """Permutation of users with no fixed point: each user receives another user's history (shuffled-history control)."""
    rng = np.random.RandomState(seed); users = np.asarray(users)
    while True:
        p = rng.permutation(len(users))
        if len(users) < 2 or (p != np.arange(len(users))).all(): return users[p]

def knn_distance(users, inter, emb, k=10, L=100, thr=3.5):
    """1 - mean cosine to the k most similar of the user's L most recent liked TRAIN items (local, not centroid, novelty)."""
    e = F.normalize(torch.tensor(np.array(emb), dtype=torch.float32), dim=-1)
    tr = inter[(inter.split == "train") & (inter.rating >= thr)].sort_values("timestamp")
    hist = {u: g.i.values[-L:] for u, g in tr[tr.u.isin(set(users))].groupby("u")}
    D = np.full((len(users), e.shape[0]), np.nan, np.float32)
    for r, u in enumerate(users):
        H = hist.get(u)
        if H is None or len(H) == 0: continue
        s = e[H] @ e.T; kk = min(k, len(H)); D[r] = ((1 - s.topk(kk, 0).values.mean(0)) / 2).clamp(0, 1).numpy()
    return D

def pareto_front(points):
    """points: dict name -> (x, y), both higher-better. Returns names on the non-dominated front sorted by x."""
    P = list(points.items())
    front = [n for n, (x, y) in P if not any((x2 >= x and y2 >= y) and (x2 > x or y2 > y) for _, (x2, y2) in P)]
    return sorted(front, key=lambda n: points[n][0])
