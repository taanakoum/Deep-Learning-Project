"""Final consolidated evaluation (Phase 2: P2+P3). Usage: python run_final.py [neumf_checkpoint]
Unexpectedness variants (NeuMF/BPR embedding cosine, genre, SerenEnhance-style co-occurrence surprisal), survey
evaluation under strict and SerRec-style lists (random-baseline relative, user bootstrap), Explore sweep with
full-catalog cost incl. RecBole-style ItemCoverage@10 / Tail%@10, and a user-diversity segment analysis."""
import json, sys, numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
from utils import *; from data import load_processed
from models import NeuMF, BPRMF; from serrec import encode_pairs, fit_head_lbfgs
from evaluation import EvalContext, score_matrix; from exploration import *; from metrics import *
from survey_eval import strict_lists, serrec_lists, ListEval
ck = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "checkpoints/neumf.pt")
cfg = load_config(); inter, a, mv = load_processed(); N, M = int(inter.u.max()) + 1, int(inter.i.max()) + 1
ctx = EvalContext(inter, N, M, cfg); a = a.reset_index(drop=True); K = 10; L2 = 10.0; LAMS = cfg["exploration"]["lambda_values"]
DG, DM = cfg["model"]["gmf_dim"], cfg["model"]["mlp_embedding_dim"]
neumf = NeuMF(N, M, DG, DM); neumf.load_state_dict(torch.load(ck, map_location="cpu")); neumf.eval()
bpr = BPRMF(N, M, DG); bpr.load_state_dict(torch.load(ROOT / "checkpoints/bpr.pt", map_location="cpu")); bpr.eval()
for p in list(neumf.parameters()) + list(bpr.parameters()): p.requires_grad = False
cnt = np.bincount(inter[(inter.split == "train") & (inter.rating >= 3.5)].i, minlength=M).astype(np.float32); lpop = np.log1p(cnt)
G, _ = genre_matrix(mv); Gu = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-8)
Hn, En, _ = user_centroids(inter, N, neumf.item_gmf.weight.numpy()); Hb, Eb, _ = user_centroids(inter, N, bpr.Q.weight.numpy())
tail = np.argsort(cnt, kind="stable")[: int(0.1 * M)]   # RecBole TailPercentage(ratio=0.1)

@torch.inference_mode()
def smat(head, users):
    out = np.zeros((len(users), M), np.float32)
    for x in range(0, len(users), 16):
        u = torch.as_tensor(users[x:x + 16])
        for b in range(0, M, 1024):
            it = torch.arange(b, min(b + 1024, M)); out[x:x + len(u), b:b + len(it)] = head(neumf.encode(u.repeat_interleave(len(it)), it.repeat(len(u)))).view(len(u), len(it)).numpy()
    return out
def bundle(users, split):
    return dict(mask=ctx.mask(split, users), R=score_matrix(neumf, users, M), Rb=score_matrix(bpr, users, M), Dn=embedding_distance(users, Hn, En),
                Db=embedding_distance(users, Hb, Eb), Dg=genre_distance(users, inter, G), Dc=cooc_surprisal(users, inter, N, M), U=np.tile(-lpop, (len(users), 1)))
res = {"checkpoint": ck}
# ---------- survey users, S cross-fitted (5-fold by user) on strict survey labels
users_s = np.unique(a.u.values); row = {u: k for k, u in enumerate(users_s)}; SB = bundle(users_s, "test")
fold = {u: k % 5 for k, u in enumerate(np.random.RandomState(1).permutation(users_s))}
Za = encode_pairs(neumf, a.u.values, a.i.values); ya = a.y_ser.values; fa = np.array([fold[u] for u in a.u.values])
SB["S"] = np.zeros_like(SB["R"])
for j in range(5):
    h = fit_head_lbfgs(Za, ya, fa != j, L2); fu = np.array([u for u in users_s if fold[u] == j]); SB["S"][[row[u] for u in fu]] = smat(h, fu)
# ---------- Spearman (descriptive) incl. partial (rank-residualised on log-popularity)
ri, ii = np.array([row[u] for u in a.u.values]), a.i.values
def partial(x, z, t):
    from scipy.stats import rankdata
    m = ~(np.isnan(x) | np.isnan(t)); rx, rz, rt = rankdata(x[m]), rankdata(z[m]), rankdata(t[m])
    res_ = lambda v: v - np.polyval(np.polyfit(rz, v, 1), rz); return float(np.corrcoef(res_(rx), res_(rt))[0, 1])
sp = {}
for nm in ("Dn", "Db", "Dg", "Dc"):
    d = SB[nm][ri, ii].astype(float)
    sp[nm] = {c: dict(rho=float(spearmanr(d, a[c], nan_policy="omit")[0]), partial_pop=partial(d, lpop[ii], a[c].astype(float).values)) for c in ("s5", "s8")}
    sp[nm]["rho_logpop"] = float(spearmanr(d, lpop[ii])[0])
res["spearman"] = sp
# ---------- list evaluations
norm = {k: normalize(SB[k], SB["mask"]) for k in ("R", "Rb", "S", "Dn", "Db", "Dg", "Dc", "U")}
COMBOS = {"R+Dn": ["Dn"], "R+Dc": ["Dc"], "R+(S+Dn)/2": ["S", "Dn"], "R+(S+Dc)/2": ["S", "Dc"], "R+(S+Dc+U)/3": ["S", "Dc", "U"], "R+U": ["U"]}
def combo(n_, lam, parts, R="R"): return lam * n_[R] + (1 - lam) * sum(n_[p] for p in parts) / len(parts)
for proto, Ld in (("strict", strict_lists(a)), ("serrec", serrec_lists(a, inter))):
    E = ListEval(Ld); r_, i_ = np.array([row[u] for u in Ld.u]), Ld.i.values; out = {"n_users": len(E.U), "random": {k: float(E.rand[k].mean()) for k in E.ks}}
    sc = {"Popularity": SB["U"] * -1, "InvPopularity": SB["U"], "BPR-MF R": SB["Rb"], "NeuMF R": SB["R"], "SerRec S (OOF)": SB["S"],
          "D NeuMF": SB["Dn"], "D BPR": SB["Db"], "D genre": SB["Dg"], "D cooc-surprisal": SB["Dc"]}
    out["scorers"] = {nm: {f"ndcg{k}": E.summary(m[r_, i_], k) for k in E.ks} for nm, m in sc.items()}
    out["explore"] = {f"{c}@{lam}": {f"ndcg{k}": E.summary(combo(norm, lam, parts)[r_, i_], k) for k in E.ks} for c, parts in COMBOS.items() for lam in LAMS}
    res[proto] = out; print(proto, "done", flush=True)
# ---------- RQ2 transfer recheck on this backbone, both protocols (5-fold user-grouped cross-fitting)
from sklearn.metrics import average_precision_score
tr = {}
for proto, Ld in (("strict", strict_lists(a)), ("serrec", serrec_lists(a, inter))):
    E = ListEval(Ld); r_, i_ = np.array([row[u] for u in Ld.u]), Ld.i.values; yl = Ld.y.values
    fl = np.array([fold[u] for u in Ld.u])
    Zp = encode_pairs(neumf, Ld.u.values, i_)
    Zr = []
    for sd_ in (1000, 1001, 1002):
        set_seed(sd_); Zr.append(encode_pairs(NeuMF(N, M, DG, DM).eval(), Ld.u.values, i_))
    ex = np.c_[SB["Dn"][r_, i_], SB["Dg"][r_, i_], SB["Dc"][r_, i_]]; ex = np.nan_to_num(ex, nan=np.nanmean(ex))
    Xp = torch.tensor(np.c_[ex, lpop[i_]], dtype=torch.float32); Xn = torch.tensor(ex, dtype=torch.float32)
    feats = {"pretrained z": [Zp], "random frozen z (3 inits)": Zr, "explicit + popularity": [Xp], "explicit w/o popularity": [Xn],
             "pretrained z + explicit w/o popularity": [torch.cat([Zp, Xn], 1)]}
    out = {}
    for nm, Zs in feats.items():
        aps, n3 = [], []
        for Z in Zs:
            oof = np.zeros(len(Ld))
            for j in range(5):
                h = fit_head_lbfgs(Z, yl, fl != j, L2)
                with torch.no_grad(): oof[fl == j] = h(Z[fl == j]).numpy()
            aps.append(average_precision_score(yl, oof)); n3.append(E.summary(oof, 3))
        out[nm] = dict(ap=float(np.mean(aps)), ndcg3=float(np.mean([x["ndcg"] for x in n3])), vs_random=float(np.mean([x["vs_random"] for x in n3])),
                       ci=n3[0]["ci"], prevalence=float(yl.mean()))
    tr[proto] = out
res["transfer"] = tr; print("transfer done", flush=True)
# ---------- full-catalog cost on fixed relevance users (val for lambda selection, test for reporting)
hA = fit_head_lbfgs(Za, ya, np.ones(len(ya), bool), L2); cost = {}
for split in ("val", "test"):
    us = ctx.users[split]; B = bundle(us, split); B["S"] = smat(hA, us); nb = {k: normalize(B[k], B["mask"]) for k in ("R", "S", "Dn", "Dc", "U")}
    tg = ctx.targets(split, us); cost[split] = {}
    for c, parts in COMBOS.items():
        for lam in LAMS:
            f = np.where(B["mask"], combo(nb, lam, parts), -np.inf); r, top = relevance_metrics(f, B["mask"], tg, K)
            cost[split][f"{c}@{lam}"] = dict(ndcg=r["ndcg"], recall=r["recall"], hr=r["hr"], ild=ild(top, Gu), nov=novelty(top, cnt),
                                             coverage=len(np.unique(top)) / M, tail=float(np.isin(top, tail).mean()))
    print(split, "cost done", flush=True)
res["full_catalog"] = cost
# ---------- pre-registered lambda rule: on VALIDATION users, max strict survey NDCG@3 (val-split survey users only) s.t. NDCG_val >= 95% of lambda=1
Ls = strict_lists(a); Lv = Ls[Ls.u.isin(set(a[a.survey_split == "val"].u))].reset_index(drop=True); Ev = ListEval(Lv); rv, iv = np.array([row[u] for u in Lv.u]), Lv.i.values
sel = {}
for c, parts in COMBOS.items():
    base = cost["val"][f"{c}@1.0"]["ndcg"]; ok = [l for l in LAMS if l < 1 and cost["val"][f"{c}@{l}"]["ndcg"] >= 0.95 * base]
    sv = {l: Ev.summary(combo(norm, l, parts)[rv, iv], 3)["ndcg"] for l in [1.0] + ok}
    best = max(ok, key=lambda l: sv[l]) if ok else None
    sel[c] = dict(feasible=ok, val_survey=sv, chosen=best if best is not None and sv[best] > sv[1.0] else None)
res["lambda_selection"] = sel
# ---------- segment analysis: users split at median historical genre-ILD (Sun et al. 2023: exploration preference differs by diversity)
liked = inter[(inter.split == "train") & (inter.rating >= 3.5)]
def hist_div(u):
    it = liked[liked.u == u].sort_values("timestamp").i.values[-100:]; g = Gu[it]; c = g @ g.T; iu = np.triu_indices(len(it), 1)
    return float((1 - c[iu]).mean()) if len(it) > 1 else np.nan
hd = {u: hist_div(u) for u in users_s}; med = np.nanmedian(list(hd.values())); seg = {}
for name, keep in (("narrow", lambda u: hd[u] <= med), ("broad", lambda u: hd[u] > med)):
    Lg = Ls[Ls.u.map(keep)].reset_index(drop=True); Eg = ListEval(Lg); rg, ig = np.array([row[u] for u in Lg.u]), Lg.i.values
    seg[name] = {f"R+(S+Dc)/2@{l}": Eg.summary(combo(norm, l, ["S", "Dc"])[rg, ig], 3) for l in (1.0, 0.7, 0.5, 0.0)}
res["segments"] = dict(median_hist_ild=float(med), results=seg)
(ROOT / "results/final.json").write_text(json.dumps(res, indent=1, default=float)); print("saved")
