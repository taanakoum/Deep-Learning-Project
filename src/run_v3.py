"""SerRec-style protocol (Pandey et al. 2018) + SOG-style unpopularity term (Kotkov et al.).
Candidate list per survey user = judged survey movies + <=5 assumed negatives sampled from the user's val/test-window
ratings (never seen by the NeuMF backbone, avoiding a 'was in backbone training' leak). 5-fold user-grouped cross-fitting."""
import json, numpy as np, torch
from run_experiments import *
from serrec import fit_head_lbfgs
rng = np.random.RandomState(7); L2 = 10.0
users_all = np.unique(a.u.values); row = {u: k for k, u in enumerate(users_all)}
# ---- candidate lists
pool = inter[inter.split.isin(["val", "test"]) & inter.u.isin(set(users_all))]
surv_pairs = set(zip(a.u, a.i)); rows = [dict(u=r.u, i=r.i, y=r.y_ser, assumed=0) for r in a.itertuples()]
for u, g in pool.groupby("u"):
    cand = g.i.values[[(u, i) not in surv_pairs for i in g.i.values]]
    for i in rng.choice(cand, size=min(5, len(cand)), replace=False): rows.append(dict(u=u, i=int(i), y=0, assumed=1))
Ld = __import__("pandas").DataFrame(rows).reset_index(drop=True); y = Ld.y.values
print("pairs", len(Ld), "survey", int((Ld.assumed == 0).sum()), "assumed neg", int(Ld.assumed.sum()), "pos", int(y.sum()), flush=True)
SB = bundle(users_all, "test"); ri = np.array([row[u] for u in Ld.u]); ii = Ld.i.values
def pair(key): return SB[key][ri, ii]
lpop = np.log1p(cnt[ii]); Dn_p, Dg_p, Db_p = pair("Dn"), pair("Dg"), pair("Db")
def mk(seed=None):
    m = NeuMF(N, M, 16, 32, 0.1)
    if seed is None: m.load_state_dict(torch.load(ROOT / "checkpoints/neumf.pt"))
    else: set_seed(seed)
    for p in m.parameters(): p.requires_grad = False
    return m.eval() if seed is None else NeuMF(N, M, 16, 32, 0.1).eval()
mp = mk(); set_seed(1000); mr = NeuMF(N, M, 16, 32, 0.1).eval()
Zp = encode_pairs(mp, Ld.u.values, ii); Zr = encode_pairs(mr, Ld.u.values, ii)
X = torch.tensor(np.c_[Dn_p, Dg_p, lpop], dtype=torch.float32)
feats = {"head z (pretrained)": Zp, "head z (random frozen)": Zr, "head z+explicit (pretrained)": torch.cat([Zp, X], 1), "explicit only (D_nm,D_gen,logpop)": X,
         "explicit w/o popularity (D_nm,D_gen)": X[:, :2], "head z+explicit w/o pop": torch.cat([Zp, X[:, :2]], 1)}
fold = {u: i % 5 for i, u in enumerate(np.random.RandomState(1).permutation(users_all))}; fa = np.array([fold[u] for u in Ld.u])
oof = {k: np.zeros(len(Ld)) for k in feats}
for k, Z in feats.items():
    for j in range(5):
        h = fit_head_lbfgs(Z, y, fa != j, L2)
        with torch.no_grad(): oof[k][fa == j] = h(Z[fa == j]).numpy()
# ---- scorers on lists
sc = {"Popularity": lpop, "InvPopularity": -lpop, "BPR-MF R": pair("Rb"), "NeuMF R": pair("R"), "D NeuMF": Dn_p, "D genre": Dg_p, "D BPR": Db_p}
sc.update(oof)
def lists_ndcg(score, k):
    d = {}
    for u, g in Ld.groupby("u"):
        yy = g.y.values
        if yy.sum() == 0: continue
        d[u] = ndcg_at_k_binary(yy[np.argsort(-score[g.index.values], kind="stable")][:k].astype(float), int(yy.sum()), k)
    return d
def rand_d(k, nsh=200):
    d = {}
    for u, g in Ld.groupby("u"):
        yy = g.y.values
        if yy.sum() == 0: continue
        d[u] = np.mean([ndcg_at_k_binary(yy[rng.permutation(len(yy))][:k].astype(float), int(yy.sum()), k) for _ in range(nsh)])
    return d
RD = {k: rand_d(k) for k in (3, 10)}; U = np.array(sorted(RD[3]))
def summ(score, k):
    d = lists_ndcg(score, k); v = np.array([d[u] for u in U]); r = np.array([RD[k][u] for u in U]); df = v - r
    b = [df[rng.randint(0, len(U), len(U))].mean() for _ in range(1000)]
    return dict(ndcg=float(v.mean()), vs_random=float(df.mean()), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
out = {"n_users": len(U), "random": {k: float(np.mean([RD[k][u] for u in U])) for k in (3, 10)}, "scorers": {}}
for nm, s in sc.items(): out["scorers"][nm] = {f"ndcg{k}": summ(np.asarray(s, float), k) for k in (3, 10)}
# ---- SOG-style Explore with unpopularity: F = lam*R + (1-lam)*mean(S,D,U), judged on lists and cost on full catalog
SBm = SB["mask"]; Sfull = np.zeros_like(SB["R"]); hall = {}
for j in range(5):
    h = fit_head_lbfgs(Zp, y, fa != j, L2); fu = np.array([u for u in users_all if fold[u] == j])
    with torch.inference_mode():
        for x in range(0, len(fu), 16):
            uu_ = torch.as_tensor(fu[x:x + 16])
            for b in range(0, M, 1024):
                it = torch.arange(b, min(b + 1024, M)); a_ = uu_.repeat_interleave(len(it)); b_ = it.repeat(len(uu_))
                Sfull[[row[u] for u in fu[x:x + 16]], b:b + len(it)] = h(mp.encode(a_, b_)).view(len(uu_), len(it)).numpy()
Un = np.tile(-np.log1p(cnt), (len(users_all), 1)); Rn, Sn, Dn_, Un_ = (normalize(m, SBm) for m in (SB["R"], Sfull, SB["Dn"], Un))
ex = {}
for lam in cfg["exploration"]["lambda_values"]:
    for nm, comb in (("R+D", Dn_), ("R+U", Un_), ("R+(S+D+U)/3", (Sn + Dn_ + Un_) / 3), ("R+(S+D)/2", (Sn + Dn_) / 2)):
        f = lam * Rn + (1 - lam) * comb; s = f[ri, ii]; ex[f"{nm}@{lam}"] = {f"ndcg{k}": summ(s, k) for k in (3, 10)}
out["explore"] = ex
# full-catalog accuracy/diversity cost on 500 test relevance users (S from fold heads is only for survey users; use R/D/U only + S from all-data head)
hA = fit_head_lbfgs(Zp, y, np.ones(len(y), bool), L2); users = ctx.users["test"]; B = bundle(users, "test"); B["S"] = score_ser = None
with torch.inference_mode():
    Sr = np.zeros((len(users), M), np.float32)
    for x in range(0, len(users), 16):
        uu_ = torch.as_tensor(users[x:x + 16])
        for b in range(0, M, 1024):
            it = torch.arange(b, min(b + 1024, M)); a_ = uu_.repeat_interleave(len(it)); b_ = it.repeat(len(uu_))
            Sr[x:x + 16, b:b + len(it)] = hA(mp.encode(a_, b_)).view(len(uu_), len(it)).numpy()
mk_ = B["mask"]; Rt, St, Dt, Ut = normalize(B["R"], mk_), normalize(Sr, mk_), normalize(B["Dn"], mk_), normalize(np.tile(-np.log1p(cnt), (len(users), 1)), mk_)
cost = {}
for lam in cfg["exploration"]["lambda_values"]:
    f = np.where(mk_, lam * Rt + (1 - lam) * (St + Dt + Ut) / 3, -np.inf); r, top = relevance_metrics(f, mk_, ctx.targets("test", users), K)
    cost[str(lam)] = dict(ndcg=r["ndcg"], recall=r["recall"], ild=ild(top, Gu), nov=novelty(top, cnt))
out["full_catalog_cost_R+(S+D+U)/3"] = cost
(ROOT / "results/v3.json").write_text(json.dumps(out, indent=1, default=float))
print("users", out["n_users"], "random", out["random"])
for nm, v in out["scorers"].items(): print(f"{nm:40s} N@3 {v['ndcg3']['ndcg']:.3f} ({v['ndcg3']['vs_random']:+.3f} {v['ndcg3']['ci'][0]:+.3f}..{v['ndcg3']['ci'][1]:+.3f})  N@10 {v['ndcg10']['ndcg']:.3f} ({v['ndcg10']['vs_random']:+.3f})")
for k, v in ex.items():
    if k.split("@")[1] in ("1.0", "0.7", "0.5", "0.0"): print(f"{k:22s} N@3 {v['ndcg3']['ndcg']:.3f} ({v['ndcg3']['vs_random']:+.3f})  N@10 {v['ndcg10']['ndcg']:.3f}")
print({k: {a_: round(b_, 3) for a_, b_ in v.items()} for k, v in cost.items()})
