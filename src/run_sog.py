"""SOG-inspired greedy re-ranking baseline (simplified, NOT the exact algorithm of Kotkov et al.): MMR-style
F = lam*R + (1-lam)*(0.5*D + 0.5*div), div = mean genre distance to already selected items. No training."""
import json, numpy as np
from run_experiments import *
def greedy(Rn, Dn, mask, cand, lam, k):
    sel = []; pool = list(cand)
    for _ in range(min(k, len(pool))):
        best, bs = None, -1e9
        for j in pool:
            div = np.mean([1 - Gu[j] @ Gu[s] for s in sel]) if sel else 0.5
            f = lam * Rn[j] + (1 - lam) * (0.5 * Dn[j] + 0.5 * div)
            if f > bs: best, bs = j, f
        sel.append(best); pool.remove(best)
    return sel
res = {}
users = ctx.users["test"]; B = bundle(users, "test"); Rn = normalize(B["R"], B["mask"]); Dn = normalize(B["Dn"], B["mask"]); tg = ctx.targets("test", users)
for lam in (1.0, 0.8, 0.6, 0.4):
    tops = []; 
    for r in range(len(users)):
        cand = np.argsort(-np.where(B["mask"][r], lam * Rn[r] + (1 - lam) * Dn[r], -np.inf))[:100]   # prefilter 100 candidates
        tops.append(greedy(Rn[r], Dn[r], B["mask"][r], cand, lam, K))
    top = np.array(tops); nd = []; rc = []
    for r in range(len(users)):
        t = np.intersect1d(tg[r], np.where(B["mask"][r])[0])
        if len(t) == 0: continue
        rel = np.isin(top[r], t).astype(float); nd.append(ndcg_at_k_binary(rel, len(t), K)); rc.append(rel.sum() / len(t))
    res[f"relevance@{lam}"] = dict(ndcg=float(np.mean(nd)), recall=float(np.mean(rc)), ild=ild(top, Gu), nov=novelty(top, cnt))
# survey: greedy ordering of judged items per user (all survey users with a positive)
ua = np.unique(a.u.values); SB = bundle(ua, "test"); row = {u: k for k, u in enumerate(ua)}
Rs = normalize(SB["R"], SB["mask"]); Ds = normalize(SB["Dn"], SB["mask"]); out = {}
for lam in (1.0, 0.8, 0.6, 0.4, 0.0):
    v = []; rv = []
    for u, g in a.groupby("u"):
        if g.y_ser.sum() == 0: continue
        r = row[u]; items = g.i.values; order = greedy(Rs[r], Ds[r], SB["mask"][r], items, lam, len(items)); lab = dict(zip(items, g.y_ser.values))
        v.append(ndcg_at_k_binary(np.array([lab[i] for i in order[:3]], float), int(g.y_ser.sum()), 3))
    out[lam] = float(np.mean(v)); res["survey_n"] = len(v)
res["survey_ndcg3"] = out
(ROOT / "results/sog_baseline.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
