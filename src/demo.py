"""Cached scores for the Explore Mode demo (notebook 03 and app/streamlit_app.py).
All model inference happens once in build(); moving a slider only re-combines cached, per-user normalised scores:
    F = lam * R + (1 - lam) * [eta * S + (1 - eta) * D]   (+ optional unpopularity term inside the explore part)"""
import pickle, numpy as np, pandas as pd, torch
from utils import ROOT, load_config
from data import load_processed
from models import NeuMF
from evaluation import EvalContext, score_matrix
from serrec import encode_pairs, fit_head_lbfgs
from exploration import user_centroids, embedding_distance, cooc_surprisal, normalize
from analysis import knn_distance

D_TERMS = {"embedding distance (NeuMF)": "Dn", "co-occurrence surprisal": "Dc", "nearest-neighbour distance (KNN)": "Dk"}

def build(ckpt, n_users=40, l2=10.0, cache=True):
    # one cache per config: demo_cache_config_40.pkl (local subsample) / demo_cache_config_full_40.pkl (Ruche full data).
    # The cache alone is enough to run the app: copy it to another machine and no data or model is needed there.
    import os; from pathlib import Path
    cf = ROOT / "checkpoints" / f"demo_cache_{Path(os.environ.get('EXPLORE_CONFIG') or 'config.yaml').stem}_{n_users}.pkl"
    if cache and cf.exists():
        with open(cf, "rb") as f: d = pickle.load(f)
        d["mv"] = pd.DataFrame(d["mv"]); return d   # stored as plain numpy: portable across pandas versions
    cfg = load_config(); inter, a, mv = load_processed(); N, M = int(inter.u.max()) + 1, int(inter.i.max()) + 1
    ctx = EvalContext(inter, N, M, cfg); users = ctx.users["test"][:n_users]
    m = NeuMF(N, M, cfg["model"]["gmf_dim"], cfg["model"]["mlp_embedding_dim"]); m.load_state_dict(torch.load(ckpt, map_location="cpu")); m.eval()
    for p in m.parameters(): p.requires_grad = False   # frozen backbone: the serendipity head never changes relevance scores
    a = a.reset_index(drop=True); head = fit_head_lbfgs(encode_pairs(m, a.u.values, a.i.values), a.y_ser.values, np.ones(len(a), bool), l2)
    S = np.zeros((len(users), M), np.float32)
    with torch.inference_mode():
        for b in range(0, M, 2048):
            it = torch.arange(b, min(b + 2048, M)); u = torch.as_tensor(users)
            S[:, b:b + len(it)] = head(m.encode(u.repeat_interleave(len(it)), it.repeat(len(u)))).view(len(u), len(it)).numpy()
    E = m.item_gmf.weight.numpy(); H, En, _ = user_centroids(inter, N, E)
    liked = inter[(inter.split == "train") & (inter.rating >= 3.5)]
    cnt = np.bincount(liked.i, minlength=M).astype(np.float32)
    mask = ctx.mask("test", users)
    raw = dict(R=score_matrix(m, users, M), S=S, Dn=embedding_distance(users, H, En), Dc=cooc_surprisal(users, inter, N, M),
               Dk=knn_distance(users, inter, E), U=np.tile(-np.log1p(cnt), (len(users), 1)))
    nrm = {k: normalize(np.nan_to_num(v, nan=np.nanmean(v)), mask).astype(np.float32) for k, v in raw.items()}
    hist = {u: g.sort_values("timestamp").i.values[::-1] for u, g in liked[liked.u.isin(set(users))].groupby("u")}
    d = dict(users=users, mask=mask, n=nrm, mv=mv[["title", "genres"]].reset_index(drop=True), hist=hist, cnt=cnt)
    if cache:
        with open(cf, "wb") as f: pickle.dump(d | dict(mv={c: d["mv"][c].to_numpy(dtype=object) for c in d["mv"]}), f)
    return d

def genre_profile(d, u):
    gs = [g for s in d["mv"].genres.values[d["hist"].get(u, [])] for g in s.split(",") if g]
    return pd.Series(gs, dtype=object).value_counts(normalize=True)

def favourite_genres(d, u, k=4):
    return ", ".join(f"{g} {v:.0%}" for g, v in genre_profile(d, u).head(k).items())

def explain(d, u, i, prof=None):
    """Plain-language reason, from the user's genre profile and the item's popularity (training likes)."""
    prof = genre_profile(d, u) if prof is None else prof; top = set(prof.head(3).index)
    gs = [g for g in d["mv"].genres.values[i].split(",") if g]
    new = [g for g in gs if prof.get(g, 0) < 0.02]; fam = [g for g in gs if g in top]
    parts = []
    if fam: parts.append("matches your taste in " + ", ".join(fam))
    if new: parts.append("new to you: " + ", ".join(new))
    c = int(d["cnt"][i]); parts.append("hidden gem" if c < 20 else ("well known" if c > 500 else "moderately known"))
    return "; ".join(parts)

def scores(d, r, lam, eta=0.5, dterm="Dn", unpop=0.0):
    """Combined score for user row r. unpop in [0,1] mixes the unpopularity term into the explore part (SOG-style)."""
    n = d["n"]; explore = eta * n["S"][r] + (1 - eta) * n[dterm][r]; explore = (1 - unpop) * explore + unpop * n["U"][r]
    return np.where(d["mask"][r], lam * n["R"][r] + (1 - lam) * explore, -np.inf)

def top_k(d, r, lam, eta=0.5, dterm="Dn", unpop=0.0, k=10):
    f = scores(d, r, lam, eta, dterm, unpop); top = np.argsort(-f, kind="stable")[:k]; u = d["users"][r]; prof = genre_profile(d, u); n = d["n"]
    return pd.DataFrame(dict(title=d["mv"].title.values[top], genres=[g.replace(",", ", ") for g in d["mv"].genres.values[top]],
                             relevance=n["R"][r, top], serendipity=n["S"][r, top], unexpectedness=n[dterm][r, top],
                             likes=d["cnt"][top].astype(int), why=[explain(d, u, i, prof) for i in top]), index=np.arange(1, k + 1)), top

# ---- backwards-compatible helpers used by notebook 03
TERMS = {"(S + D_emb)/2": ("Dn", 0.0), "(S + D_cooc)/2": ("Dc", 0.0), "(S + D_cooc + Unpop)/3": ("Dc", 1 / 3)}
def recommend(d, r, lam, term, k=5):
    dt, up = TERMS[term]; f = scores(d, r, lam, 0.5, dt, up); top = np.argsort(-f, kind="stable")[:k]; n = d["n"]
    return [(d["mv"].title.values[i], d["mv"].genres.values[i], n["R"][r, i], n["S"][r, i], n["Dc"][r, i], int(d["cnt"][i])) for i in top]
