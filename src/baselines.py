"""Non-neural baselines and the NCF-paper evaluation protocol (He et al. 2017: rank 1 held-out item among 100 sampled negatives)."""
import numpy as np, pandas as pd, scipy.sparse as sp
from metrics import ndcg_at_k_binary

def _X(inter, splits, n_users, n_items, thr=3.5):
    d = inter[inter.split.isin(splits) & (inter.rating >= thr)]
    X = sp.csr_matrix((np.ones(len(d), np.float32), (d.u.values, d.i.values)), shape=(n_users, n_items)); X.data[:] = 1.0
    return X

def itemknn_scores(users, inter, splits, n_users, n_items):
    """score(u,i) = sum_{j in H_u} cos(i,j), cosine on binary liked co-occurrence; computed without the dense item-item matrix."""
    X = _X(inter, splits, n_users, n_items); n = np.asarray(X.sum(0)).ravel(); dinv = 1 / np.sqrt(np.maximum(n, 1))
    A = X[users].multiply(dinv[None, :]).tocsr()
    S = np.asarray(((A @ X.T) @ X).todense()) * dinv[None, :]
    return S.astype(np.float32)

def recent_counts(inter, split, n_items, days=90, thr=3.5):
    """Item like-counts in the window just before the evaluation period (val: last `days` of train; test: the val window)."""
    if split == "test":
        d = inter[(inter.split == "val") & (inter.rating >= thr)]
    else:
        tr = inter[(inter.split == "train") & (inter.rating >= thr)]; d = tr[tr.timestamp >= tr.timestamp.max() - days * 86400 * 1000]
    return np.bincount(d.i, minlength=n_items).astype(np.float32)

def ncf_protocol(S, users, ctx, split, inter, n_neg=100, k=10, seed=0):
    """Leave-latest-out: per user the most recent liked held-out item vs n_neg items unseen by the user (any split)."""
    rng = np.random.RandomState(seed); thr = 3.5
    held = inter[(inter.split == split) & (inter.rating >= thr)].sort_values("timestamp")
    allseen = inter.groupby("u").i.apply(set).to_dict(); hr, nd = [], []
    for r, u in enumerate(users):
        cand = [i for i in held[held.u == u].i.values if ctx.mask(split, np.array([u]))[0][i]]
        if not cand: continue
        t = cand[-1]; seen = allseen.get(u, set()); negs = []
        while len(negs) < n_neg:
            x = rng.randint(0, S.shape[1], 2 * n_neg); negs += [j for j in x if j not in seen and j != t][: n_neg - len(negs)]
        items = np.array([t] + negs); order = np.argsort(-S[r, items], kind="stable"); rank = int(np.where(order == 0)[0][0])
        hr.append(float(rank < k)); nd.append(1 / np.log2(rank + 2) if rank < k else 0.0)
    return dict(hr=float(np.mean(hr)), ndcg=float(np.mean(nd)), n_users=len(hr))
