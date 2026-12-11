import json, sys, torch
from utils import *; from data import load_processed
from evaluation import EvalContext, eval_relevance; from models import *; from train import train_model
cfg = load_config(); inter, a, mv = load_processed(); N, M = int(inter.u.max()) + 1, int(inter.i.max()) + 1
ctx = EvalContext(inter, N, M, cfg); res = {}
cands = {"bpr": ("bpr", lambda: BPRMF(N, M, 16)), "neumf": ("neumf", lambda: NeuMF(N, M, 16, 32, 0.1))}
import os
prev = json.load(open(ROOT / "results/relevance_training.json")) if os.path.exists(ROOT / "results/relevance_training.json") else {}
only = sys.argv[1:] or list(cands)
res.update({k: v for k, v in prev.items() if not any(k.startswith(f) for f in only)})
for fam, (kind, mk) in cands.items():
    if fam not in only: continue
    best = None
    for lr in (0.001, 0.003):
        name = f"{fam}_lr{lr}"; set_seed(cfg["seed"]); m = mk()
        h = train_model(m, kind, inter, ctx, cfg, ROOT / "checkpoints" / f"{name}.pt", lr=lr, log=lambda x: print(name, x, flush=True))
        res[name] = dict(history=h, val=eval_relevance(m, ctx, "val"), test=eval_relevance(m, ctx, "test"))
        print(name, "VAL", res[name]["val"], "TEST", res[name]["test"], flush=True)
        if best is None or res[name]["val"]["ndcg"] > res[best]["val"]["ndcg"]: best = name
    res[fam + "_selected"] = best
    import shutil; shutil.copy(ROOT / "checkpoints" / f"{best}.pt", ROOT / "checkpoints" / f"{fam}.pt")
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "relevance_training.json").write_text(json.dumps(res, indent=1, default=float))
