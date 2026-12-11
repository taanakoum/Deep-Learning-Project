"""Our implementation trained on the FULL dataset (EXPLORE_CONFIG=config_full.yaml, Colab GPU).
Global-timeline split (no leakage); evaluation: full-catalog on fixed 2,000-user samples + NCF sampled protocol
(1 held-out vs 100 negatives) on all eligible users. Models: POP, RecentPop, BPR-MF, NeuMF (joint), GMF, MLP, NeuMF-pre.
The backbone for the survey experiments is chosen on validation NDCG@10 and saved as checkpoints/neumf_backbone.pt."""
import json, shutil, numpy as np, torch
from utils import *; from data import prepare, save, load_processed, PROC
from evaluation import EvalContext, eval_relevance, eval_sampled, DEVICE; from models import *; from train import train_model
from metrics import relevance_metrics; from baselines import recent_counts
cfg = load_config(); print("device", DEVICE, "config", cfg["data"]["additional_users"], cfg["model"], flush=True)
if not (PROC / "interactions.parquet").exists():
    inter, a, mv, stats = prepare(cfg); save(inter, a, mv, stats); print(stats, flush=True)
inter, a, mv = load_processed(); N, M = int(inter.u.max()) + 1, int(inter.i.max()) + 1
ctx = EvalContext(inter, N, M, cfg); C = ROOT / "checkpoints"; C.mkdir(exist_ok=True); res = {"n_users": N, "n_items": M, "n_train": int((inter.split == "train").sum())}
DG, DM = cfg["model"]["gmf_dim"], cfg["model"]["mlp_embedding_dim"]; T = cfg["training"]
def evaluate(m, name, h=None):
    res[name] = dict(val=eval_relevance(m, ctx, "val"), test=eval_relevance(m, ctx, "test"),
                     sampled_val=eval_sampled(m, inter, ctx, "val"), sampled_test=eval_sampled(m, inter, ctx, "test"),
                     history=h, epochs=len(h) if h else None)
    (ROOT / "results/full_relevance.json").write_text(json.dumps(res, indent=1, default=float))
    print(name, "val %.4f test %.4f | sampled HR@10 test %.3f NDCG %.3f" % (res[name]["val"]["ndcg"], res[name]["test"]["ndcg"], res[name]["sampled_test"]["hr"], res[name]["sampled_test"]["ndcg"]), flush=True)
class Const(torch.nn.Module):
    def __init__(s, c): super().__init__(); s.c = torch.nn.Parameter(torch.tensor(c), requires_grad=False)
    def forward(s, u, i): return s.c[i]
cnt = np.bincount(inter[(inter.split == "train") & (inter.rating >= 3.5)].i, minlength=M).astype(np.float32)
evaluate(Const(cnt), "Popularity")
rv, rt = recent_counts(inter, "val", M), recent_counts(inter, "test", M)   # RecentPop: window before each evaluation period
res["RecentPop"] = {}
for s_, rc in (("val", rv), ("test", rt)):
    us = ctx.users[s_]; r, _ = relevance_metrics(np.tile(rc, (len(us), 1)), ctx.mask(s_, us), ctx.targets(s_, us), 10)
    res["RecentPop"][s_] = {k: float(v) for k, v in r.items()}; res["RecentPop"][f"sampled_{s_}"] = eval_sampled(Const(rc), inter, ctx, s_)
print("RecentPop", res["RecentPop"]["test"]["ndcg"], flush=True)
RF = ROOT / "results/full_relevance.json"; prev = json.loads(RF.read_text()) if RF.exists() else {}
def fit(name, m, kind="neumf", lr=None, optim="adamw"):
    if name in prev and prev[name].get("val") and (C / f"{name}.pt").exists():   # resume after a Colab disconnect
        m.load_state_dict(torch.load(C / f"{name}.pt", map_location="cpu")); res[name] = prev[name]
        RF.write_text(json.dumps(res, indent=1, default=float)); print(name, "loaded from checkpoint (resume)", flush=True); return m
    set_seed(cfg["seed"]); h = train_model(m, kind, inter, ctx, cfg, C / f"{name}.pt", device=DEVICE, lr=lr, optim=optim, log=lambda x: print(name, x, flush=True))
    m.cpu(); evaluate(m, name, h); return m
fit("bpr", BPRMF(N, M, DG), "bpr", lr=0.003)
fit("neumf", NeuMF(N, M, DG, DM, cfg["model"]["dropout"]))
g = fit("gmf", NeuMF(N, M, DG, DM, mode="gmf")); p = fit("mlp", NeuMF(N, M, DG, DM, mode="mlp"))
fit("neumf_pre", neumf_from_pretrained(g, p, N, M, DG, DM, cfg["model"]["dropout"]))
best = max(("neumf", "neumf_pre"), key=lambda k: res[k]["val"]["ndcg"]); res["backbone"] = best
shutil.copy(C / f"{best}.pt", C / "neumf_backbone.pt"); shutil.copy(C / f"{best}.pt", C / "neumf.pt")
(ROOT / "results/full_relevance.json").write_text(json.dumps(res, indent=1, default=float)); print("backbone:", best)
