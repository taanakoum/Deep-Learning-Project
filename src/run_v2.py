"""Revised protocol (after Opus diagnosis): converged head, cross-fitted S, random-baseline-relative survey NDCG@3, RecentPop."""
import json, numpy as np, torch
from sklearn.metrics import average_precision_score
from run_experiments import *
from serrec import fit_head_lbfgs
rng = np.random.RandomState(0); R_ = {}
y = a.y_ser.values; sp = a.survey_split.values
# ---- 1. choose l2 on val (train on train split)
def make_neumf(seed=None):
    m = NeuMF(N, M, 16, 32, 0.1) if seed is None else (set_seed(seed), NeuMF(N, M, 16, 32, 0.1))[1]
    if seed is None: m.load_state_dict(torch.load(ROOT / "checkpoints/neumf.pt"))
    for p in m.parameters(): p.requires_grad = False
    return m.eval()
Zp = encode_pairs(make_neumf(), a.u.values, a.i.values)
Zr = [encode_pairs(make_neumf(1000 + s), a.u.values, a.i.values) for s in range(3)]
grid = [1e-3, 1e-2, 1e-1, 1, 10, 100]
apv = {}
for l2 in grid:
    h = fit_head_lbfgs(Zp, y, sp == "train", l2)
    with torch.no_grad(): apv[l2] = float(average_precision_score(y[sp == "val"], h(Zp[sp == "val"]).numpy()))
L2 = max(apv, key=apv.get); R_["l2_val_ap"] = apv; R_["l2"] = L2; print("l2", apv, L2, flush=True)
# ---- 2. user-grouped repeated CV: pretrained vs random-frozen
users_all = np.unique(a.u.values)
def cv_ap(Z, reps=10, k=5):
    out = []; oof_all = []
    for r in range(reps):
        r_ = np.random.RandomState(r); perm = r_.permutation(users_all); fold = {u: i % k for i, u in enumerate(perm)}
        f = np.array([fold[u] for u in a.u.values]); oof = np.zeros(len(a))
        for j in range(k):
            h = fit_head_lbfgs(Z, y, f != j, L2)
            with torch.no_grad(): oof[f == j] = h(Z[f == j]).numpy()
        out.append(average_precision_score(y, oof)); oof_all.append(oof)
    return np.array(out), oof_all
ap_p, oof_p = cv_ap(Zp); ap_r = np.mean([cv_ap(z)[0] for z in Zr], 0)
# paired user-bootstrap of AP difference (using rep-0 OOF; random = first random net)
oof_r0 = cv_ap(Zr[0], reps=1)[1][0]; bs = []
for _ in range(500):
    pick = rng.choice(users_all, len(users_all)); idx = np.concatenate([np.where(a.u.values == u)[0] for u in pick])
    if y[idx].sum(): bs.append(average_precision_score(y[idx], oof_p[0][idx]) - average_precision_score(y[idx], oof_r0[idx]))
R_["transfer_cv"] = dict(pretrained_ap=float(ap_p.mean()), pretrained_sd=float(ap_p.std()), random_ap=float(ap_r.mean()), random_sd=float(ap_r.std()),
                         prevalence=float(y.mean()), diff_boot_mean=float(np.mean(bs)), diff_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
print(R_["transfer_cv"], flush=True)
# ---- 3. survey protocol on ALL survey users, cross-fitted S
fold = {u: i % 5 for i, u in enumerate(np.random.RandomState(1).permutation(users_all))}; fa = np.array([fold[u] for u in a.u.values])
SB = bundle(users_all, "test"); row = {u: k for k, u in enumerate(users_all)}
S_oof = np.zeros_like(SB["R"])
@torch.inference_mode()
def smat(hd, users, ub=16, ib=1024):
    out = np.zeros((len(users), M), np.float32)
    for x in range(0, len(users), ub):
        u = torch.as_tensor(users[x:x + ub])
        for b in range(0, M, ib):
            it = torch.arange(b, min(b + ib, M)); uu = u.repeat_interleave(len(it)); ii = it.repeat(len(u))
            out[x:x + len(u), b:b + len(it)] = hd(neumf.encode(uu, ii)).view(len(u), len(it)).numpy()
    return out
for j in range(5):
    hd = fit_head_lbfgs(Zp, y, fa != j, L2); fu = np.array([u for u in users_all if fold[u] == j])
    S_oof[[row[u] for u in fu]] = smat(hd, fu)
SB["S"] = S_oof
ri = np.array([row[u] for u in a.u.values]); ii_ = a.i.values; uvals = a.u.values
def per_user_ndcg(sc, k=3):
    out = {}
    for u in np.unique(uvals):
        m = uvals == u; yy = y[m]
        if yy.sum() == 0: continue
        out[u] = ndcg_at_k_binary(yy[np.argsort(-sc[m], kind="stable")][:k].astype(float), int(yy.sum()), k)
    return out
def rand_ndcg(nsh=300):
    res = {}
    for u in np.unique(uvals):
        m = uvals == u; yy = y[m]
        if yy.sum() == 0: continue
        res[u] = np.mean([ndcg_at_k_binary(yy[rng.permutation(len(yy))][:3].astype(float), int(yy.sum()), 3) for _ in range(nsh)])
    return res
RAND = rand_ndcg(); U = np.array(sorted(RAND)); rand_m = np.mean([RAND[u] for u in U])
def summarize(sc):
    d = per_user_ndcg(sc); v = np.array([d[u] for u in U]); diff = v - np.array([RAND[u] for u in U])
    b = [diff[rng.randint(0, len(U), len(U))].mean() for _ in range(1000)]
    return dict(ndcg3=float(v.mean()), vs_random=float(diff.mean()), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
def sc_of(f): return f[ri, ii_]
mask = SB["mask"]; surv = {"random": dict(ndcg3=float(rand_m), vs_random=0.0, n_users=len(U))}
simple = {"Popularity": SB["pop"], "InvPopularity": -SB["pop"], "BPR-MF R": SB["Rb"], "NeuMF R": SB["R"], "SerRec S (OOF)": SB["S"],
          "D genre": SB["Dg"], "D BPR": SB["Db"], "D NeuMF": SB["Dn"]}
for nm, f in simple.items(): surv[nm] = summarize(sc_of(np.where(mask, f, -np.inf)))
for lam in cfg["exploration"]["lambda_values"]:
    for cn, d, mode in (("R+D_neumf", "Dn", "RD"), ("R+D_genre", "Dg", "RD"), ("R+S+D_neumf", "Dn", "RSD"), ("BPR+D_bpr", "Db", "RD")):
        R0 = "Rb" if cn.startswith("BPR") else "R"
        f = explore(SB[R0], SB["S"], SB[d], mask, lam, mode); surv[f"{cn}@{lam}"] = summarize(sc_of(f))
R_["survey_all_users"] = surv
# within-user AUC of scorers
# ---- 4. RecentPop relevance baseline (test: val-window counts)
va = inter[(inter.split == "val") & (inter.rating >= 3.5)]; rc = np.bincount(va.i, minlength=M).astype(np.float32)
users = ctx.users["test"]; mk = ctx.mask("test", users)
r, top = relevance_metrics(np.tile(rc, (len(users), 1)), mk, ctx.targets("test", users), K); R_["RecentPop_test"] = dict(ndcg=r["ndcg"], recall=r["recall"], hr=r["hr"], ild=ild(top, Gu))
(ROOT / "results/v2.json").write_text(json.dumps(R_, indent=1, default=float))
print(R_["RecentPop_test"], flush=True)
for k, v in surv.items(): print(f"{k:26s} {v['ndcg3']:.3f}  vs_rand {v['vs_random']:+.3f}  {v.get('ci95','')}")
