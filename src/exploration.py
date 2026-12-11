import numpy as np, torch, torch.nn.functional as F

def user_centroids(inter, n_users, emb, L=100, thr=3.5):
    """Mean of normalised embeddings of each user's L most recent liked TRAIN items; valid mask returned."""
    e = F.normalize(torch.as_tensor(emb), dim=-1).numpy()
    tr = inter[(inter.split == "train") & (inter.rating >= thr)].sort_values("timestamp")
    H = np.zeros((n_users, e.shape[1]), np.float32); valid = np.zeros(n_users, bool)
    for u, g in tr.groupby("u"):
        h = e[g.i.values[-L:]].mean(0); H[u] = h / (np.linalg.norm(h) + 1e-8); valid[u] = True
    return H, e, valid

def embedding_distance(users, H, E):
    return np.clip((1 - H[users] @ E.T) / 2, 0, 1)

def genre_matrix(mv):
    gs = sorted({g for s in mv.genres for g in s.split(",") if g})
    G = np.zeros((len(mv), len(gs)), np.float32)
    for r, s in enumerate(mv.genres.values):
        for g in s.split(","):
            if g: G[r, gs.index(g)] = 1
    return G, gs

def genre_distance(users, inter, G, L=None, thr=3.5):
    """1-cos(user genre profile, item genre vec). Missing-genre items get the user's mean distance (documented fallback)."""
    Gbar = G / (np.abs(G).sum(1, keepdims=True) + 1e-8)       # L1 normalised
    unit = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-8)
    has = G.sum(1) > 0
    tr = inter[(inter.split == "train") & (inter.rating >= thr)]
    grp = {u: g.i.values for u, g in tr.groupby("u")}
    D = np.zeros((len(users), G.shape[0]), np.float32)
    for r, u in enumerate(users):
        its = grp.get(u, np.array([], int)); its = its[has[its]]
        if len(its) == 0: D[r] = 0.5; continue
        gu = Gbar[its].mean(0); gu = gu / (np.linalg.norm(gu) + 1e-8)
        d = 1 - unit @ gu; d[~has] = d[has].mean(); D[r] = d
    return np.clip(D, 0, 1)

def normalize(x, mask):
    """Per-user min-max over eligible items; ineligible -> -inf-safe 0 (masked at ranking)."""
    big = np.where(mask, x, np.nan)
    mn = np.nanmin(big, 1, keepdims=True); mx = np.nanmax(big, 1, keepdims=True)
    return np.where(mask, (x - mn) / (mx - mn + 1e-8), 0.0)

def explore(R, S, D, mask, lam, mode):
    """mode: 'R' | 'RD' | 'RSD' | 'S'. Inputs raw [U,M]; returns scores (ineligible = -inf)."""
    Rn, Sn, Dn = (normalize(x, mask) if x is not None else None for x in (R, S, D))
    if mode == "R": f = Rn
    elif mode == "S": f = Sn
    elif mode == "RD": f = lam * Rn + (1 - lam) * Dn
    elif mode == "RSD": f = lam * Rn + (1 - lam) * 0.5 * (Sn + Dn)
    else: raise ValueError(mode)
    return np.where(mask, f, -np.inf)

def cooc_surprisal(users, inter, n_users, n_items, L=100, mu=1.0, thr=3.5):
    """SerenEnhance-style unexpectedness (Fu et al. 2023), adapted to collaborative co-occurrence:
    p(i|x) = (n(i,x) + mu*pop(i)) / (n(x) + mu);  p(i|u) = mean_{x in H_u} p(i|x);  D = -log p(i|u).
    Train-period liked items only; the target user's own row is removed from all counts (no self-leak)."""
    import scipy.sparse as sp
    tr = inter[(inter.split == "train") & (inter.rating >= thr)]
    X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr.u.values, tr.i.values)), shape=(n_users, n_items))
    X.data[:] = 1.0; X.sum_duplicates(); X.data[:] = 1.0
    n = np.asarray(X.sum(0)).ravel(); hist = {u: g.sort_values("timestamp").i.values[-L:] for u, g in tr[tr.u.isin(set(users))].groupby("u")}
    out = np.zeros((len(users), n_items), np.float32); rows, cols, vals = [], [], []; denom = np.zeros(len(users))
    for r, u in enumerate(users):
        H = hist.get(u)
        if H is None or len(H) == 0: continue
        w = 1.0 / (len(H) * (n[H] - 1 + mu)); rows += [r] * len(H); cols += list(H); vals += list(w); denom[r] = w.sum()
    W = sp.csr_matrix((vals, (rows, cols)), shape=(len(users), n_items))
    T = np.asarray((X.T @ (X @ W.T)).T.todense()) if sp.issparse(X @ W.T) else (X.T @ (X @ W.T)).T
    Xu = X[users]; own = np.asarray(Xu.multiply(W).sum(1)).ravel()            # own-user co-occurrence contribution
    T = T - Xu.toarray() * own[:, None]
    pop = (n[None, :] - Xu.toarray() + 1) / (n_users - 1 + n_items)   # Laplace-smoothed popularity prior
    p = T + mu * pop * denom[:, None]
    D = -np.log(np.clip(p, 1e-12, None)); D[denom == 0] = np.nan
    return D.astype(np.float32)
