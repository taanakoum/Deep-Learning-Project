"""Cached scores for the interactive Explore Mode demo (no inference per slider move)."""
import numpy as np, pandas as pd, torch
from utils import ROOT, load_config
from data import load_processed
from models import NeuMF
from evaluation import EvalContext, score_matrix
from serrec import encode_pairs, fit_head_lbfgs
from exploration import user_centroids, embedding_distance, cooc_surprisal, normalize

def build(ckpt, n_users=40, l2=10.0):
    cfg = load_config(); inter, a, mv = load_processed(); N, M = int(inter.u.max()) + 1, int(inter.i.max()) + 1
    ctx = EvalContext(inter, N, M, cfg); users = ctx.users["test"][:n_users]
    m = NeuMF(N, M, cfg["model"]["gmf_dim"], cfg["model"]["mlp_embedding_dim"]); m.load_state_dict(torch.load(ckpt, map_location="cpu")); m.eval()
    for p in m.parameters(): p.requires_grad = False
    a = a.reset_index(drop=True); head = fit_head_lbfgs(encode_pairs(m, a.u.values, a.i.values), a.y_ser.values, np.ones(len(a), bool), l2)
    S = np.zeros((len(users), M), np.float32)
    with torch.inference_mode():
        for b in range(0, M, 2048):
            it = torch.arange(b, min(b + 2048, M)); u = torch.as_tensor(users)
            S[:, b:b + len(it)] = head(m.encode(u.repeat_interleave(len(it)), it.repeat(len(u)))).view(len(u), len(it)).numpy()
    H, E, _ = user_centroids(inter, N, m.item_gmf.weight.numpy())
    cnt = np.bincount(inter[(inter.split == "train") & (inter.rating >= 3.5)].i, minlength=M).astype(np.float32)
    mask = ctx.mask("test", users)
    raw = dict(R=score_matrix(m, users, M), S=S, Dn=embedding_distance(users, H, E), Dc=cooc_surprisal(users, inter, N, M), U=np.tile(-np.log1p(cnt), (len(users), 1)))
    nrm = {k: normalize(np.nan_to_num(v, nan=np.nanmean(v)), mask) for k, v in raw.items()}
    liked = inter[(inter.split == "train") & (inter.rating >= 3.5)]
    return dict(users=users, mask=mask, n=nrm, mv=mv, liked=liked, cnt=cnt)

TERMS = {"(S + D_emb)/2": ["S", "Dn"], "(S + D_cooc)/2": ["S", "Dc"], "(S + D_cooc + Unpop)/3": ["S", "Dc", "U"]}

def recommend(d, r, lam, term, k=5):
    n = d["n"]; parts = TERMS[term]
    f = lam * n["R"][r] + (1 - lam) * sum(n[p][r] for p in parts) / len(parts)
    f = np.where(d["mask"][r], f, -np.inf); top = np.argsort(-f)[:k]
    return [(d["mv"].title.values[i], d["mv"].genres.values[i], n["R"][r, i], n["S"][r, i], n["Dc"][r, i], int(d["cnt"][i])) for i in top]

def favourite_genres(d, u, k=4):
    gs = pd.Series([g for s in d["mv"].genres.values[d["liked"][d["liked"].u == u].i.values] for g in s.split(",") if g]).value_counts(normalize=True)
    return ", ".join(f"{g} {v:.0%}" for g, v in gs.head(k).items())
