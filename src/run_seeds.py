import json, sys, torch
from utils import *; from data import load_processed
from evaluation import EvalContext, eval_relevance; from models import *; from train import train_model
cfg = load_config(); inter, a, mv = load_processed(); N, M = int(inter.u.max()) + 1, int(inter.i.max()) + 1
ctx = EvalContext(inter, N, M, cfg); res = {}
for seed in (123, 2026):
    for fam, lr in (("bpr", 0.003), ("neumf", 0.003)):
        cfg["seed"] = seed; set_seed(seed)
        m = BPRMF(N, M, 16) if fam == "bpr" else NeuMF(N, M, 16, 32, 0.1)
        h = train_model(m, fam, inter, ctx, cfg, ROOT / "checkpoints" / f"{fam}_seed{seed}.pt", lr=lr, log=lambda x: None)
        res[f"{fam}_seed{seed}"] = dict(val=eval_relevance(m, ctx, "val"), test=eval_relevance(m, ctx, "test"), epochs=len(h))
        print(fam, seed, res[f"{fam}_seed{seed}"], flush=True)
        (ROOT / "results/seeds.json").write_text(json.dumps(res, default=float))
