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
from analysis import percentile_rank, logit_cluster, derangement, knn_distance, pareto_front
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
                Db=embedding_distance(users, Hb, Eb), Dg=genre_distance(users, inter, G), Dc=cooc_surprisal(users, inter, N, M), Dk=knn_distance(users, inter, neumf.item_gmf.weight.numpy()), U=np.tile(-lpop, (len(users), 1)))
res = {"checkpoint": ck}
ETAS = (0.0, 0.25, 0.5, 0.75, 1.0)   # F = lam*R + (1-lam)*(eta*S + (1-eta)*D)
# ---------- survey users, S cross-fitted (5-fold by user) on strict survey labels
users_s = np.unique(a.u.values); row = {u: k for k, u in enumerate(users_s)}; SB = bundle(users_s, "val")   # mask = train-seen only, so SerRec-style assumed negatives from the val window stay eligible (not zeroed by normalize)
fold = {u: k % 5 for k, u in enumerate(np.random.RandomState(1).permutation(users_s))}
Za = encode_pairs(neumf, a.u.values, a.i.values); ya = a.y_ser.values; fa = np.array([fold[u] for u in a.u.values])
SB["S"] = np.zeros_like(SB["R"])
for j in range(5):
    h = fit_head_lbfgs(Za, ya, fa != j, L2); fu = np.array([u for u in users_s if fold[u] == j]); SB["S"][[row[u] for u in fu]] = smat(h, fu)
# ---------- shuffled-history control: each survey user's D computed from ANOTHER user's history (derangement)
sh = derangement(users_s, seed=3)
SB.update(Dn_shuf=embedding_distance(sh, Hn, En), Dg_shuf=genre_distance(sh, inter, G), Dc_shuf=cooc_surprisal(sh, inter, N, M),
          Dk_shuf=knn_distance(sh, inter, neumf.item_gmf.weight.numpy()))
# ---------- Spearman (descriptive) incl. partial (rank-residualised on log-popularity)
ri, ii = np.array([row[u] for u in a.u.values]), a.i.values
def partial(x, z, t):
    from scipy.stats import rankdata
    m = ~(np.isnan(x) | np.isnan(t)); rx, rz, rt = rankdata(x[m]), rankdata(z[m]), rankdata(t[m])
    res_ = lambda v: v - np.polyval(np.polyfit(rz, v, 1), rz); return float(np.corrcoef(res_(rx), res_(rt))[0, 1])
sp = {}
for nm in ("Dn", "Db", "Dg", "Dc", "Dk", "Dn_shuf", "Dg_shuf", "Dc_shuf", "Dk_shuf"):
    d = SB[nm][ri, ii].astype(float)
    sp[nm] = {c: dict(rho=float(spearmanr(d, a[c], nan_policy="omit")[0]), partial_pop=partial(d, lpop[ii], a[c].astype(float).values)) for c in ("s5", "s8")}
    sp[nm]["rho_logpop"] = float(spearmanr(d, lpop[ii])[0])
res["spearman"] = sp
# ---------- list evaluations
norm = {k: normalize(SB[k], SB["mask"]) for k in ("R", "Rb", "S", "Dn", "Db", "Dg", "Dc", "Dk", "U")}
COMBOS = {"R+Dn": ["Dn"], "R+Dc": ["Dc"], "R+Dk": ["Dk"], "R+(S+Dn)/2": ["S", "Dn"], "R+(S+Dc)/2": ["S", "Dc"], "R+(S+Dk)/2": ["S", "Dk"],
          "R+(S+Dc+U)/3": ["S", "Dc", "U"], "R+U": ["U"]}
def combo(n_, lam, parts, R="R"): return lam * n_[R] + (1 - lam) * sum(n_[p] for p in parts) / len(parts)
def combo_eta(n_, lam, eta, D): return lam * n_["R"] + (1 - lam) * (eta * n_["S"] + (1 - eta) * n_[D])
ETA_D = ("Dn", "Dc")
for proto, Ld in (("strict", strict_lists(a)), ("serrec", serrec_lists(a, inter))):
    E = ListEval(Ld); r_, i_ = np.array([row[u] for u in Ld.u]), Ld.i.values; out = {"n_users": len(E.U), "random": {k: float(E.rand[k].mean()) for k in E.ks}}
    sc = {"Popularity": SB["U"] * -1, "InvPopularity": SB["U"], "BPR-MF R": SB["Rb"], "NeuMF R": SB["R"], "SerRec S (OOF)": SB["S"],
          "D NeuMF": SB["Dn"], "D BPR": SB["Db"], "D genre": SB["Dg"], "D cooc-surprisal": SB["Dc"], "D KNN": SB["Dk"],
          "D NeuMF (shuffled history)": SB["Dn_shuf"], "D genre (shuffled history)": SB["Dg_shuf"],
          "D cooc-surprisal (shuffled history)": SB["Dc_shuf"], "D KNN (shuffled history)": SB["Dk_shuf"]}
    out["scorers"] = {nm: {f"ndcg{k}": E.summary(m[r_, i_], k) for k in E.ks} for nm, m in sc.items()}
    out["explore"] = {f"{c}@{lam}": {f"ndcg{k}": E.summary(combo(norm, lam, parts)[r_, i_], k) for k in E.ks} for c, parts in COMBOS.items() for lam in LAMS}
    out["explore_eta"] = {f"{D}|eta{eta}@{lam}": {f"ndcg{k}": E.summary(combo_eta(norm, lam, eta, D)[r_, i_], k) for k in E.ks}
                          for D in ETA_D for eta in ETAS for lam in LAMS}
    # H1: is survey serendipity explained by the model's own relevance rank once popularity is controlled?
    yl, gu = Ld.y.values.astype(int), Ld.u.values; pr = percentile_rank(SB["R"], SB["mask"], r_, i_); lp = lpop[i_]
    out["h1_logit"] = {"R_pct + logpop": logit_cluster(np.c_[pr, lp], yl, gu, ["R_pct", "logpop"]),
                       "R_pct": logit_cluster(pr[:, None], yl, gu, ["R_pct"]), "logpop": logit_cluster(lp[:, None], yl, gu, ["logpop"]),
                       "S + logpop": logit_cluster(np.c_[SB["S"][r_, i_], lp], yl, gu, ["S", "logpop"]),
                       "Dc + logpop": logit_cluster(np.c_[SB["Dc"][r_, i_], lp], yl, gu, ["Dc", "logpop"]),
                       "Dn + logpop": logit_cluster(np.c_[SB["Dn"][r_, i_], lp], yl, gu, ["Dn", "logpop"])}
    res[proto] = out; print(proto, "done", flush=True)
# ---------- RQ2 transfer recheck on this backbone, both protocols (5-fold user-grouped cross-fitting)
from sklearn.metrics import average_precision_score, roc_auc_score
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
    F8 = np.c_[SB["R"][r_, i_], SB["Rb"][r_, i_], SB["Dn"][r_, i_], SB["Db"][r_, i_], SB["Dg"][r_, i_], SB["Dc"][r_, i_], SB["Dk"][r_, i_], lpop[i_]]
    F8 = torch.tensor(np.nan_to_num(F8, nan=0.0), dtype=torch.float32)   # 8 explicit features (feature-aware head)
    feats = {"pretrained z": [Zp], "random frozen z (3 inits)": Zr, "explicit + popularity": [Xp], "explicit w/o popularity": [Xn],
             "pretrained z + explicit w/o popularity": [torch.cat([Zp, Xn], 1)], "pretrained z + 8 features": [torch.cat([Zp, F8], 1)],
             "pretrained z [pos_weight=none]": ([Zp], "none"), "pretrained z [pos_weight=inverse]": ([Zp], "inverse")}
    out = {}
    for nm, Zs in feats.items():
        Zs, pw = Zs if isinstance(Zs, tuple) else (Zs, "sqrt"); aps, aucs, n3 = [], [], []
        for Z in Zs:
            oof = np.zeros(len(Ld))
            for j in range(5):
                h = fit_head_lbfgs(Z, yl, fl != j, L2, pos_weight=pw)
                with torch.no_grad(): oof[fl == j] = h(Z[fl == j]).numpy()
            aps.append(average_precision_score(yl, oof)); aucs.append(roc_auc_score(yl, oof)); n3.append(E.summary(oof, 3))
        out[nm] = dict(ap=float(np.mean(aps)), auroc=float(np.mean(aucs)), ndcg3=float(np.mean([x["ndcg"] for x in n3])),
                       vs_random=float(np.mean([x["vs_random"] for x in n3])), ci=n3[0]["ci"], prevalence=float(yl.mean()), n_params=int(Zs[0].shape[1] + 1))
    tr[proto] = out
res["transfer"] = tr; print("transfer done", flush=True)
# ---------- full-catalog cost on fixed relevance users (val for lambda selection, test for reporting)
hA = fit_head_lbfgs(Za, ya, np.ones(len(ya), bool), L2); cost = {}
for split in ("val", "test"):
    us = ctx.users[split]; B = bundle(us, split); B["S"] = smat(hA, us); nb = {k: normalize(B[k], B["mask"]) for k in ("R", "S", "Dn", "Dc", "Dk", "U")}
    tg = ctx.targets(split, us); cost[split] = {}
    def rec(key, F_):
        f = np.where(B["mask"], F_, -np.inf); r, top = relevance_metrics(f, B["mask"], tg, K)
        cost[split][key] = dict(ndcg=r["ndcg"], recall=r["recall"], hr=r["hr"], ild=ild(top, Gu), nov=novelty(top, cnt),
                                coverage=len(np.unique(top)) / M, tail=float(np.isin(top, tail).mean()))
    for c, parts in COMBOS.items():
        for lam in LAMS: rec(f"{c}@{lam}", combo(nb, lam, parts))
    for D in ETA_D:
        for eta in ETAS:
            for lam in LAMS: rec(f"{D}|eta{eta}@{lam}", combo_eta(nb, lam, eta, D))
    del B, nb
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
# ---------- matched-accuracy selection over ALL (combo, eta, lambda) configs on VALIDATION, then reported once on test;
# plus the descriptive test Pareto front (full-catalog NDCG@10 vs strict survey NDCG@3 over random)
def fscore(key):
    if "|eta" in key: D, rest = key.split("|eta"); eta, lam = rest.split("@"); return combo_eta(norm, float(lam), float(eta), D)
    c, lam = key.rsplit("@", 1); return combo(norm, float(lam), COMBOS[c])
base = cost["val"]["R+Dn@1.0"]["ndcg"]; keys = list(cost["val"]); res["matched_accuracy"] = {}
# Both survey protocols (strict = judged only; serrec = paper's, + assumed negatives) and two accuracy budgets (5% strict, 10% common
# in re-ranking work). Selection on validation survey users only; the chosen config is evaluated once on test survey users.
for proto, Lall in (("strict", Ls), ("serrec", serrec_lists(a, inter))):
    sub = lambda s: Lall[Lall.u.isin(set(a[a.survey_split == s].u))].reset_index(drop=True)
    Lv_, Lt_ = sub("val"), sub("test"); Ev_, Et_ = ListEval(Lv_), ListEval(Lt_)
    rv_, iv_, rt_, it_ = np.array([row[u] for u in Lv_.u]), Lv_.i.values, np.array([row[u] for u in Lt_.u]), Lt_.i.values
    vs_all = {k: Ev_.summary(fscore(k)[rv_, iv_], 3, nb=50)["vs_random"] for k in keys}
    for budget in (0.05, 0.10):
        ok = [k for k in keys if cost["val"][k]["ndcg"] >= (1 - budget) * base]; kbest = max(ok, key=vs_all.get)
        res["matched_accuracy"][f"{proto}|budget{budget}"] = dict(
            n_configs=len(keys), n_feasible=len(ok), chosen=kbest, val_vs_random=vs_all[kbest], val_base_vs_random=vs_all["R+Dn@1.0"],
            test_survey=Et_.summary(fscore(kbest)[rt_, it_], 3), test_survey_base=Et_.summary(fscore("R+Dn@1.0")[rt_, it_], 3),
            test_cost=cost["test"][kbest], test_cost_base=cost["test"]["R+Dn@1.0"])
res["pareto_test"] = {}
for proto in ("strict", "serrec"):
    ex_ = res[proto]["explore"] | res[proto]["explore_eta"]; pts = {k: (cost["test"][k]["ndcg"], ex_[k]["ndcg3"]["vs_random"]) for k in keys}
    res["pareto_test"][proto] = dict(front=pareto_front(pts), points={k: list(v) for k, v in pts.items()})
print("matched-accuracy:", {k: v["chosen"] for k, v in res["matched_accuracy"].items()}, flush=True)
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
