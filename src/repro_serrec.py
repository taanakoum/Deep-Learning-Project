"""Paper-faithful reproduction of SerRec (Pandey, Kotkov, Semenov, CIKM 2018), sec. 3.2-3.5.
Relevance: ALL training.csv ratings as implicit feedback (rated=1), GMF (8 factors) and MLP ([64,32,16,8]) pretrained
separately with 4 sampled negatives, Adam, lr 0.001 (GMF) / 0.01 (MLP). SerRec: GMF+MLP frozen, NeuMF output layer
(16->1) tuned on serendipity labels to convergence. Survey: all 2,150 answers (union of 6 definitions) + 5 assumed negatives
per user sampled from the user's training ratings; 75/25 tuning/test pair split; NDCG@1..10 per user.
Deviations (CPU budget): batch size and epochs set by argv; repeated random splits give variability the paper does not report.
Usage: python repro_serrec.py pretrain EPOCHS BATCH [TAG]  |  python repro_serrec.py evaluate N_SPLITS rated|unrated [TAG]
TAG keeps a variant apart (e.g. b256 = batch 256 as in the paper): checkpoints/repro_TAG/, results/repro_serrec_TAG.json.
Env: REPRO_NOTL_CONVERGE=1 (train NoTL to convergence), REPRO_SKIP_NOTL=1 (split-luck runs)."""
import os, sys, time, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from utils import ROOT, set_seed
from models import NeuMF
from data import RAW, load_survey
from metrics import ndcg_at_k_binary
RUN_TAG = sys.argv[4] if len(sys.argv) > 4 else ""   # e.g. b256: checkpoints/repro_b256/, results/repro_serrec*_b256.json
OUT = ROOT / ("checkpoints/repro" + (f"_{RUN_TAG}" if RUN_TAG else "")); OUT.mkdir(parents=True, exist_ok=True); CACHE = ROOT / "data/processed/repro_all.parquet"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cpu": torch.set_num_threads(max(1, torch.get_num_threads() // 2))

def load_all():
    if CACHE.exists(): d = pd.read_parquet(CACHE)
    else:
        t = pd.read_csv(RAW / "training.csv"); a = pd.read_csv(RAW / "answers.csv", encoding="utf-8-sig")
        users = np.sort(t.userId.unique()); items = np.sort(t.movieId.unique())   # survey-only movies get indices appended later
        um = pd.Series(np.arange(len(users)), index=users); im = pd.Series(np.arange(len(items)), index=items)
        d = pd.DataFrame(dict(u=um[t.userId].values.astype(np.int32), i=im[t.movieId].values.astype(np.int32), userId=t.userId.values, movieId=t.movieId.values))
        CACHE.parent.mkdir(parents=True, exist_ok=True); d.to_parquet(CACHE)
    nu, ni = int(d.u.max()) + 1, int(d.i.max()) + 1
    um = d.drop_duplicates("userId").set_index("userId").u; im = d.drop_duplicates("movieId").set_index("movieId").i
    return d, um, im

def pretrain(epochs, B):
    d, um, im = load_all(); a = pd.read_csv(RAW / "answers.csv", encoding="utf-8-sig")
    import os
    if os.environ.get("REPRO_MAX_ROWS"): d = d.sample(int(os.environ["REPRO_MAX_ROWS"]), random_state=0)   # smoke tests only
    nu = len(um); ni = len(im) + len(set(a.movieId) - set(im.index))   # index space of the full mapping
    print("ratings", len(d), "users", nu, "items", ni, flush=True)
    pu, pi = d.u.values.astype(np.int64), d.i.values.astype(np.int64); keys = np.sort(pu * ni + pi)
    for mode, lr in (("gmf", 0.001), ("mlp", 0.01)):
        set_seed(42); rng = np.random.RandomState(42)
        m = NeuMF(nu, ni, d_gmf=8, d_mlp=32, dropout=0.0, mode=mode)
        for e in (m.user_gmf, m.item_gmf, m.user_mlp, m.item_mlp): nn.init.normal_(e.weight, std=0.01)   # official NCF init
        m.to(DEV); opt = torch.optim.Adam(m.parameters(), lr=lr); log = []
        for ep in range(epochs):
            t0 = time.time(); perm = rng.permutation(len(pu)); u_ = pu[perm]
            neg = rng.randint(0, ni, size=(len(u_), 4))
            for _ in range(10):
                k = u_[:, None] * ni + neg; pos_ = np.searchsorted(keys, k); bad = keys[np.minimum(pos_, len(keys) - 1)] == k
                if not bad.any(): break
                neg[bad] = rng.randint(0, ni, size=bad.sum())
            tot = 0.0; nb = 0; m.train()
            for s in range(0, len(perm), B):
                uu = torch.as_tensor(u_[s:s + B], device=DEV); ii = torch.as_tensor(pi[perm[s:s + B]], device=DEV); nn_ = torch.as_tensor(neg[s:s + B], device=DEV)
                U = torch.cat([uu, uu.repeat_interleave(4)]); I = torch.cat([ii, nn_.reshape(-1)])
                y = torch.cat([torch.ones(len(uu), device=DEV), torch.zeros(4 * len(uu), device=DEV)])
                loss = F.binary_cross_entropy_with_logits(m(U, I), y); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
                if ep == 0 and nb == 200: print(mode, "200 steps in %.1fs -> est. epoch %.0fs" % (time.time() - t0, (time.time() - t0) / 200 * len(perm) / B), flush=True)
            log.append(dict(epoch=ep + 1, loss=tot / nb, sec=time.time() - t0)); print(mode, log[-1], flush=True)
            torch.save(dict(state={k: v.cpu() for k, v in m.state_dict().items()}, nu=nu, ni=ni, log=log, batch=B), OUT / f"{mode}.pt")

def evaluate(n_splits=20, neg_source="rated"):
    """neg_source: 'rated' = assumed negatives from the user's own training ratings (default); 'unrated' = movies the user never rated."""
    d, um, im = load_all(); a = load_survey(); g, p = torch.load(OUT / "gmf.pt"), torch.load(OUT / "mlp.pt"); nu, ni = g["nu"], g["ni"]
    extra = sorted(set(a.movieId) - set(im.index)); im = pd.concat([im, pd.Series(np.arange(int(d.i.max()) + 1, int(d.i.max()) + 1 + len(extra)), index=extra)])
    G = NeuMF(nu, ni, 8, 32, 0.0, mode="gmf"); G.load_state_dict(g["state"]); P = NeuMF(nu, ni, 8, 32, 0.0, mode="mlp"); P.load_state_dict(p["state"])
    for x in (G, P):
        x.eval()
        for q in x.parameters(): q.requires_grad = False
    rng = np.random.RandomState(0); surv = set(zip(a.userId, a.movieId))
    neg = d[d.userId.isin(set(a.userId))].groupby("userId")
    rows = [dict(userId=r.userId, movieId=r.movieId, y=r.y_ser, assumed=0) for r in a.itertuples()]
    for uid, gr in neg:
        c = gr.movieId.values[[(uid, x) not in surv for x in gr.movieId.values]]
        if neg_source == "unrated": c = np.setdiff1d(im.index.values[: int(d.i.max()) + 1], gr.movieId.values)
        for x in rng.choice(c, size=min(5, len(c)), replace=False): rows.append(dict(userId=uid, movieId=int(x), y=0, assumed=1))
    L = pd.DataFrame(rows); L["u"] = um[L.userId].values; L["i"] = im[L.movieId].values; y = L.y.values
    with torch.no_grad(): Z = torch.cat([G.encode(torch.as_tensor(L.u.values), torch.as_tensor(L.i.values)), P.encode(torch.as_tensor(L.u.values), torch.as_tensor(L.i.values))], 1)
    cnt = np.bincount(d.i.values, minlength=ni).astype(float)
    print("pairs", len(L), "pos", int(y.sum()), "assumed", int(L.assumed.sum()), flush=True)
    def head_fit(Ztr, ytr):
        h = nn.Linear(Ztr.shape[1], 1); opt = torch.optim.Adam(h.parameters(), lr=0.001); yt = torch.as_tensor(ytr, dtype=torch.float32); prev = 1e9
        for it in range(20000):   # 'tuned till convergence using a learning rate of 0.001' (full batch)
            l = F.binary_cross_entropy_with_logits(h(Ztr).squeeze(-1), yt); opt.zero_grad(); l.backward(); opt.step()
            if it % 200 == 0:
                if prev - l.item() < 1e-6: break
                prev = l.item()
        return h
    def notl_fit(tr_idx, seed):
        set_seed(seed); m = NeuMF(nu, ni, 8, 32, 0.0).to(DEV); opt = torch.optim.Adam(m.parameters(), lr=0.001)
        U, I, Y = (torch.as_tensor(x, device=DEV) for x in (L.u.values[tr_idx], L.i.values[tr_idx], y[tr_idx].astype(np.float32)))
        # default: 20 epochs. REPRO_NOTL_CONVERGE=1: train until the full training loss improves < 1e-4 over 5 epochs (max 500)
        conv = os.environ.get("REPRO_NOTL_CONVERGE") == "1"; hist = []
        for ep in range(500 if conv else 20):
            pr = torch.randperm(len(U), device=DEV)
            for s in range(0, len(U), 256):
                b = pr[s:s + 256]; l = F.binary_cross_entropy_with_logits(m(U[b], I[b]), Y[b]); opt.zero_grad(); l.backward(); opt.step()
            if conv:
                with torch.no_grad(): hist.append(F.binary_cross_entropy_with_logits(m(U, I), Y).item())
                if len(hist) > 5 and hist[-6] - hist[-1] < 1e-4: break
        if conv: notl_epochs.append(len(hist))
        m.eval(); return m.cpu()
    def ndcg_curve(idx, score, ks=range(1, 11)):
        out = {k: [] for k in ks}; sub = L.iloc[idx]
        for uid, gr in sub.groupby("userId"):
            yy = gr.y.values
            if yy.sum() == 0: continue
            o = np.argsort(-score[gr.index.values], kind="stable")
            for k in ks: out[k].append(ndcg_at_k_binary(yy[o][:k].astype(float), int(yy.sum()), k))
        return {k: float(np.mean(v)) for k, v in out.items()}
    res = []; notl_epochs = []
    for sp in range(n_splits):
        # 75/25 split of USERS: the paper's NDCG@1 values are multiples of 1/33, i.e. averages over ~33 test users,
        # each ranking that user's complete list (survey movies + assumed negatives)
        r_ = np.random.RandomState(100 + sp); us = r_.permutation(L.userId.unique()); te_u = set(us[: len(us) // 4])
        te = np.where(L.userId.isin(te_u))[0]; tr = np.where(~L.userId.isin(te_u))[0]
        h = head_fit(Z[tr], y[tr])
        with torch.no_grad(): s_ser = h(Z).squeeze(-1).numpy()
        skip_notl = os.environ.get("REPRO_SKIP_NOTL") == "1"   # split-luck analysis (many splits) does not need NoTL
        if not skip_notl:
            m = notl_fit(tr, sp)
            with torch.no_grad(): s_notl = m(torch.as_tensor(L.u.values), torch.as_tensor(L.i.values)).numpy()
        rnd = np.mean([list(ndcg_curve(te, r_.rand(len(L))).values()) for _ in range(50)], 0)
        res.append(dict(Random=dict(zip(range(1, 11), rnd)), POP=ndcg_curve(te, cnt[L.i.values]), UNPOP=ndcg_curve(te, -cnt[L.i.values]),
                        SerRec=ndcg_curve(te, s_ser), **({} if skip_notl else dict(SerRec_NoTL=ndcg_curve(te, s_notl)))))
        res[-1]["n_test_users_with_pos"] = int(L.iloc[te].groupby("userId").y.sum().gt(0).sum())
        print("split", sp, {k: round(v[3], 3) for k, v in res[-1].items() if isinstance(v, dict)}, "users", res[-1]["n_test_users_with_pos"], flush=True)
    summ = {m_: {k: dict(mean=float(np.mean([r[m_][k] for r in res])), sd=float(np.std([r[m_][k] for r in res]))) for k in range(1, 11)} for m_ in res[0] if m_ != "n_test_users_with_pos"}
    paper = {"POP": [0.0303, 0.0606, 0.0606, 0.0909, 0.1146, 0.1948, 0.2518, 0.2994, 0.3550, 0.4078], "Random": [0.0909, 0.1969, 0.3262, 0.3895, 0.4248, 0.4529, 0.5036, 0.5339, 0.5639, 0.5674],
             "UNPOP": [0.3636, 0.4393, 0.5017, 0.5651, 0.6478, 0.6633, 0.6849, 0.6849, 0.7040, 0.7040], "SerRec_NoTL": [0.2727, 0.4091, 0.5420, 0.6490, 0.6960, 0.7135, 0.7135, 0.7236, 0.7236, 0.7236],
             "SerRec": [0.4848, 0.5455, 0.6269, 0.6505, 0.6907, 0.7186, 0.7363, 0.7452, 0.7614, 0.7614]}
    reach = {m_: float(np.mean([r[m_][3] >= paper[m_][2] for r in res])) for m_ in paper if m_ in res[0]}   # share of splits reaching the paper's N@3
    tag = ("" if neg_source == "rated" else f"_{neg_source}") + ("_notlconv" if os.environ.get("REPRO_NOTL_CONVERGE") == "1" else "") + ("" if n_splits == 20 else f"_n{n_splits}") + (f"_{RUN_TAG}" if RUN_TAG else "")
    (ROOT / f"results/repro_serrec{tag}.json").write_text(json.dumps(dict(ours=summ, neg_source=neg_source, share_splits_reaching_paper_n3=reach, per_split=res, notl_epochs=notl_epochs, paper=paper, n_pairs=len(L), n_pos=int(y.sum()), splits=n_splits, n_test_users_with_pos=float(np.mean([r["n_test_users_with_pos"] for r in res])),
                                                                     pretrain_log=dict(gmf=g["log"], mlp=p["log"], batch=g["batch"])), indent=1))
    for m_ in summ: print(f"{m_:12s} ours N@3 {summ[m_][3]['mean']:.3f}±{summ[m_][3]['sd']:.3f}  paper {paper[m_][2]:.3f}  splits>=paper {reach.get(m_, float('nan')):.3f}")

if __name__ == "__main__":
    if sys.argv[1] == "pretrain": pretrain(int(sys.argv[2]), int(sys.argv[3]))
    else: evaluate(int(sys.argv[2]) if len(sys.argv) > 2 else 20, sys.argv[3] if len(sys.argv) > 3 else "rated")
