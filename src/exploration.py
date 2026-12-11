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
