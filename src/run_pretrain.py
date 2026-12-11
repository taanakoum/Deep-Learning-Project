"""P1: NeuMF with GMF/MLP pretraining (He et al. 2017; guoyang9/NCF NeuMF-pre). Usage: python run_pretrain.py SEED"""
import json, sys, torch
from utils import *; from data import load_processed
from evaluation import EvalContext, eval_relevance; from models import *; from train import train_model
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
cfg = load_config(); cfg["seed"] = seed; inter, a, mv = load_processed(); N, M = int(inter.u.max()) + 1, int(inter.i.max()) + 1
ctx = EvalContext(inter, N, M, cfg); res = {}; C = ROOT / "checkpoints"
def run(name, m, **kw):
    h = train_model(m, "neumf", inter, ctx, cfg, C / f"{name}_s{seed}.pt", log=lambda x: None, **kw)
    res[name] = dict(val=eval_relevance(m, ctx, "val"), test=eval_relevance(m, ctx, "test"), epochs=len(h), history=h)
    print(name, seed, "val %.4f test %.4f ep %d" % (res[name]["val"]["ndcg"], res[name]["test"]["ndcg"], len(h)), flush=True); return m
set_seed(seed); g = run("gmf", NeuMF(N, M, mode="gmf"), lr=0.003)
set_seed(seed); p = run("mlp", NeuMF(N, M, mode="mlp"), lr=0.003)
set_seed(seed); run("neumf_pre_sgd", neumf_from_pretrained(g, p, N, M), lr=0.001, optim="sgd")
set_seed(seed); run("neumf_pre_adamw", neumf_from_pretrained(g, p, N, M), lr=0.001)
(ROOT / f"results/pretrain_s{seed}.json").write_text(json.dumps(res, default=float))
