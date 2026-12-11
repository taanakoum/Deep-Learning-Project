import json, numpy as np, torch, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from utils import *; from data import load_processed
from models import NeuMF, BPRMF; from serrec import *; from evaluation import *
from exploration import *; from metrics import *
cfg = load_config(); inter, a, mv = load_processed(); N, M = int(inter.u.max()) + 1, int(inter.i.max()) + 1
ctx = EvalContext(inter, N, M, cfg); a = a.reset_index(drop=True); K = cfg["evaluation"]["top_k"]
neumf = NeuMF(N, M, 16, 32, 0.1); neumf.load_state_dict(torch.load(ROOT / "checkpoints/neumf.pt")); neumf.eval()
bpr = BPRMF(N, M, 16); bpr.load_state_dict(torch.load(ROOT / "checkpoints/bpr.pt")); bpr.eval()
hs = torch.load(ROOT / "checkpoints/serhead_pretrained.pt")
head = SerHead(hs["mu"], hs["sd"]); head.load_state_dict(hs); head.eval()
cnt = np.bincount(inter[(inter.split == "train") & (inter.rating >= 3.5)].i, minlength=M).astype(np.float32)
G, genres = genre_matrix(mv); Gu = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-8)
Hn, En, _ = user_centroids(inter, N, neumf.item_gmf.weight.detach().numpy())
Hb, Eb, _ = user_centroids(inter, N, bpr.Q.weight.detach().numpy())

@torch.inference_mode()
def ser_matrix(users, ub=16, ib=1024):
    out = np.zeros((len(users), M), np.float32)
    for x in range(0, len(users), ub):
        u = torch.as_tensor(users[x:x + ub]); 
        for b in range(0, M, ib):
            it = torch.arange(b, min(b + ib, M)); uu = u.repeat_interleave(len(it)); ii = it.repeat(len(u))
            out[x:x + len(u), b:b + len(it)] = head(neumf.encode(uu, ii)).view(len(u), len(it)).numpy()
    return out

def bundle(users, split):
    users = np.asarray(users)
    return dict(users=users, mask=ctx.mask(split, users), R=score_matrix(neumf, users, M), Rb=score_matrix(bpr, users, M),
                S=ser_matrix(users), Dn=embedding_distance(users, Hn, En), Db=embedding_distance(users, Hb, Eb),
                Dg=genre_distance(users, inter, G), pop=np.tile(cnt, (len(users), 1)))
def sub(split):
    s = a[a.survey_split == split]; return s, np.unique(s.u.values)

# configs: name -> (R key, D key, mode)
CFG = {"Popularity": ("pop", None, "R"), "InvPopularity": ("pop", None, "INV"), "BPR-MF": ("Rb", None, "R"), "NeuMF": ("R", None, "R"),
       "SerRec": ("R", None, "S"), "GenreExplore": ("R", "Dg", "RD"), "EmbeddingExplore": ("R", "Dn", "RD"),
       "BPRDistExplore": ("R", "Db", "RD"), "SerRec+Explore": ("R", "Dn", "RSD")}
def scores(B, cname, lam):
    r, d, mode = CFG[cname]
    if mode == "INV": return np.where(B["mask"], -B[r], -np.inf)
    return explore(B[r], B["S"], B[d] if d else None, B["mask"], lam, mode)

def evaluate(cname, lam, split, RB, SB, srv):
    out = {}
    f = scores(RB, cname, lam); r, top = relevance_metrics(f, RB["mask"], ctx.targets(split, RB["users"]), K)
    out.update(ndcg=r["ndcg"], recall=r["recall"], hr=r["hr"], ild=ild(top, Gu), nov=novelty(top, cnt))
    fs = scores(SB, cname, lam); row = {u: k for k, u in enumerate(SB["users"])}
    sc = fs[[row[u] for u in srv.u.values], srv.i.values]
    v, n = survey_ndcg(srv.u.values, sc, srv.y_ser.values, cfg["evaluation"]["survey_top_k"])
    out.update(surv_ndcg3=v, surv_n=n, surv_ap=float(average_precision_score(srv.y_ser.values, np.where(np.isfinite(sc), sc, -1e9))))
    return out

if __name__ == "__main__":
    lams = cfg["exploration"]["lambda_values"]; res = {}
    for split in ("val", "test"):
        srv, su = sub(split); RB = bundle(ctx.users[split], split); SB = bundle(su, split); res[split] = {}
        for cname, (_, _, mode) in CFG.items():
            for lam in (lams if mode in ("RD", "RSD") else [1.0]):
                res[split][f"{cname}@{lam}"] = evaluate(cname, lam, split, RB, SB, srv)
        print(split, "done", flush=True)
    # lambda selection on validation per explore config
    sel = {}
    for cname in ("GenreExplore", "EmbeddingExplore", "BPRDistExplore", "SerRec+Explore"):
        A1 = res["val"][f"{cname}@1.0"]["ndcg"]; best = None
        for lam in lams:
            v = res["val"][f"{cname}@{lam}"]
            if lam < 1.0 and v["ndcg"] >= (1 - cfg["evaluation"]["max_accuracy_degradation"]) * A1:
                if best is None or v["surv_ndcg3"] > res["val"][f"{cname}@{best}"]["surv_ndcg3"]: best = lam
        sel[cname] = best
    res["selected_lambda"] = sel
    # Spearman distance vs s5 / s8 (descriptive; all retained survey rows)
    SBall = bundle(np.unique(a.u.values), "test"); row = {u: k for k, u in enumerate(SBall["users"])}
    ri = [row[u] for u in a.u.values]; sp = {}
    for nm, key in (("NeuMF", "Dn"), ("BPR-MF", "Db"), ("Genre", "Dg")):
        d = SBall[key][ri, a.i.values]
        sp[nm] = {c: float(spearmanr(d, a[c], nan_policy="omit")[0]) for c in ("s5", "s8")}
    res["spearman"] = sp
    (ROOT / "results/experiments.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(sel), json.dumps(sp))
    rows = []
    for cname, (_, _, mode) in CFG.items():
        lam = sel.get(cname) if mode in ("RD", "RSD") else 1.0
        if lam is None: lam = 1.0
        for sp_ in ("val", "test"):
            rows.append(dict(model=cname, lam=lam, split=sp_, **res[sp_][f"{cname}@{lam}"]))
    df = pd.DataFrame(rows); df.to_csv(ROOT / "results/main_table.csv", index=False)
    print(df[df.split == "test"].round(4).to_string())
