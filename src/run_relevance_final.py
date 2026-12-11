"""F1-F5 final relevance comparison. Usage: python run_relevance_final.py SEED
Tuned configs from results/tuning.json (val only). Each model: early-stopped on val -> val/test metrics; then refit on
train+val for the val-selected epoch count -> test metrics (seen = train+val). Baselines: POP, RecentPop, ItemKNN,
hybrid (z(score) + beta*z(log1p recent counts), beta chosen on val). NCF protocol (1 held-out vs 100 negatives) alongside."""
import json, sys, numpy as np, torch
from utils import *; from data import load_processed
from evaluation import EvalContext, score_matrix; from models import *; from train import train_model
from metrics import relevance_metrics, ndcg_at_k_binary; from baselines import *
seed = int(sys.argv[1]); cfg = load_config(); cfg["seed"] = seed
inter, a, mv = load_processed(); N, M = int(inter.u.max()) + 1, int(inter.i.max()) + 1; ctx = EvalContext(inter, N, M, cfg)
tun = json.load(open(ROOT / "results/tuning.json")); C = ROOT / "checkpoints"; res = {}
def per_user(S, split):
    us = ctx.users[split]; mk = ctx.mask(split, us); tg = ctx.targets(split, us); s = np.where(mk, S, -np.inf)
    top = np.argsort(-s, 1)[:, :10]; out = []
    for r in range(len(us)):
        t = np.intersect1d(tg[r], np.where(mk[r])[0])
        out.append(ndcg_at_k_binary(np.isin(top[r], t).astype(float), len(t), 10) if len(t) else np.nan)
    return np.array(out)
def metrics(S, split):
    us = ctx.users[split]; r, _ = relevance_metrics(S, ctx.mask(split, us), ctx.targets(split, us), 10)
    r = {k: float(v) for k, v in r.items()}; r["ncf"] = ncf_protocol(S, us, ctx, split, inter, seed=seed) if split == "test" else None; return r
def z(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-8)
rec = {s: np.log1p(recent_counts(inter, s, M)) for s in ("val", "test")}
def hybrid(name, Sval, Stest):
    betas = [0, 0.1, 0.25, 0.5, 1, 2, 4]; mv_ = {b: metrics(z(Sval) + b * z(np.tile(rec["val"], (len(Sval), 1))), "val")["ndcg"] for b in betas}
    b = max(mv_, key=mv_.get); res[f"{name}+recency"] = dict(beta=b, val_by_beta=mv_, test_refit=metrics(z(Stest) + b * z(np.tile(rec["test"], (len(Stest), 1))), "test"))
def fit(fam, c, ckname, refit_ep=None, init=None, lr=0.003, mode="both"):
    set_seed(seed); m = init if init is not None else (BPRMF(N, M, c["dim"]) if fam == "bpr" else NeuMF(N, M, c["dim"], 2 * c["dim"], 0.1, mode=mode))
    h = train_model(m, "bpr" if fam == "bpr" else "neumf", inter, ctx, cfg, C / ckname, lr=lr, K=c["K"], l2=c["l2"], epochs=40, patience=5,
                    refit_epochs=refit_ep, log=lambda x: None)
    return m, h
def best_ep(h): return max(h, key=lambda e: e["val_ndcg"])["epoch"]
pu = {}
for fam in ("bpr", "neumf"):
    c = tun[f"{fam}|BEST"]; m, h = fit(fam, c, f"{fam}_tuned_s{seed}.pt"); ep = best_ep(h)
    Sv, St = score_matrix(m, ctx.users["val"], M), score_matrix(m, ctx.users["test"], M)
    mr, _ = fit(fam, c, f"{fam}_tuned_refit_s{seed}.pt", refit_ep=ep); Str = score_matrix(mr, ctx.users["test"], M)
    res[fam] = dict(config=c, best_epoch=ep, val=metrics(Sv, "val"), test=metrics(St, "test"), test_refit=metrics(Str, "test"), curve=[e["val_ndcg"] for e in h])
    pu[fam] = per_user(Str, "test"); hybrid(fam, Sv, Str); print(fam, seed, res[fam]["val"]["ndcg"], res[fam]["test_refit"]["ndcg"], flush=True)
# NeuMF-pre on the tuned NeuMF config: GMF & MLP pretrained separately, 0.5 blend, AdamW fine-tune (lr 1e-3)
c = tun["neumf|BEST"]
g, hg = fit("neumf", c, f"gmf_tuned_s{seed}.pt", mode="gmf"); p, hp = fit("neumf", c, f"mlp_tuned_s{seed}.pt", mode="mlp")
m, h = fit("neumf", c, f"neumfpre_tuned_s{seed}.pt", init=neumf_from_pretrained(g, p, N, M, c["dim"], 2 * c["dim"]), lr=0.001); ep = best_ep(h)
Sv, St = score_matrix(m, ctx.users["val"], M), score_matrix(m, ctx.users["test"], M)
gr, _ = fit("neumf", c, f"gmf_tuned_refit_s{seed}.pt", refit_ep=best_ep(hg), mode="gmf"); pr, _ = fit("neumf", c, f"mlp_tuned_refit_s{seed}.pt", refit_ep=best_ep(hp), mode="mlp")
mr, _ = fit("neumf", c, f"neumfpre_tuned_refit_s{seed}.pt", refit_ep=ep, init=neumf_from_pretrained(gr, pr, N, M, c["dim"], 2 * c["dim"]), lr=0.001)
Str = score_matrix(mr, ctx.users["test"], M)
res["neumf_pre"] = dict(config=c, best_epoch=ep, gmf_val=max(e["val_ndcg"] for e in hg), mlp_val=max(e["val_ndcg"] for e in hp),
                        val=metrics(Sv, "val"), test=metrics(St, "test"), test_refit=metrics(Str, "test"), curve=[e["val_ndcg"] for e in h])
pu["neumf_pre"] = per_user(Str, "test"); hybrid("neumf_pre", Sv, Str); print("neumf_pre", seed, res["neumf_pre"]["val"]["ndcg"], res["neumf_pre"]["test_refit"]["ndcg"], flush=True)
# deterministic baselines (test uses train+val history, same as refit)
def counts(splits): d = inter[inter.split.isin(splits) & (inter.rating >= 3.5)]; return np.bincount(d.i, minlength=M).astype(np.float32)
for nm, fv, ft in (("Popularity", counts(["train"]), counts(["train", "val"])), ("RecentPop", np.expm1(rec["val"]), np.expm1(rec["test"]))):
    res[nm] = dict(val=metrics(np.tile(fv, (len(ctx.users["val"]), 1)), "val"), test_refit=metrics(np.tile(ft, (len(ctx.users["test"]), 1)), "test"))
Kv, Kt = itemknn_scores(ctx.users["val"], inter, ["train"], N, M), itemknn_scores(ctx.users["test"], inter, ["train", "val"], N, M)
res["ItemKNN"] = dict(val=metrics(Kv, "val"), test_refit=metrics(Kt, "test")); hybrid("ItemKNN", Kv, Kt)
# paired user bootstrap of test-refit NDCG differences vs BPR
rng = np.random.RandomState(seed); res["paired_vs_bpr"] = {}
for fam in ("neumf", "neumf_pre"):
    d = pu[fam] - pu["bpr"]; d = d[~np.isnan(d)]; b = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)]
    res["paired_vs_bpr"][fam] = dict(mean=float(d.mean()), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
(ROOT / f"results/relevance_final_s{seed}.json").write_text(json.dumps(res, indent=1, default=float)); print("saved", seed)
