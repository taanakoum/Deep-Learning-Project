"""F0: matched tuning budget for BPR-MF and NeuMF (same sequential grid, selection on validation NDCG@10 only).
Stages: negatives K {2,4} -> dim {16,32,64} -> embedding L2 {0,1e-6,1e-5,1e-4}; lr fixed at 0.003 (best for both earlier).
Max 40 epochs, patience 5. Writes results/tuning.json incrementally."""
import json, sys, torch
from utils import *; from data import load_processed
from evaluation import EvalContext; from models import *; from train import train_model
cfg = load_config(); inter, a, mv = load_processed(); N, M = int(inter.u.max()) + 1, int(inter.i.max()) + 1
ctx = EvalContext(inter, N, M, cfg); out_p = ROOT / "results/tuning.json"
res = json.load(open(out_p)) if out_p.exists() else {}
def build(fam, c):
    return BPRMF(N, M, c["dim"]) if fam == "bpr" else NeuMF(N, M, c["dim"], 2 * c["dim"], 0.1)
def run(fam, c):
    key = f"{fam}|K{c['K']}|d{c['dim']}|l2{c['l2']}"
    if key in res: return res[key]["best_val"]
    set_seed(cfg["seed"]); m = build(fam, c)
    h = train_model(m, fam, inter, ctx, cfg, ROOT / "checkpoints/_tune.pt", lr=0.003, K=c["K"], l2=c["l2"], epochs=40, patience=5, log=lambda x: None)
    best = max(h, key=lambda e: e["val_ndcg"])
    res[key] = dict(config=c, best_val=best["val_ndcg"], best_epoch=best["epoch"], epochs_run=len(h), curve=[e["val_ndcg"] for e in h])
    out_p.write_text(json.dumps(res, indent=1)); print(key, "val %.4f @ep %d/%d" % (best["val_ndcg"], best["epoch"], len(h)), flush=True)
    return best["val_ndcg"]
fams = sys.argv[1:] or ["bpr", "neumf"]
for fam in fams:
    c = dict(K=2, dim=16, l2=None)
    for stage, vals in (("K", [2, 4]), ("dim", [16, 32, 64]), ("l2", [None, 0.0, 1e-6, 1e-5, 1e-4])):
        scores = {v: run(fam, {**c, stage: v}) for v in vals}; c[stage] = max(scores, key=scores.get)
        print(fam, "stage", stage, "->", c[stage], flush=True)
    res[f"{fam}|BEST"] = c; out_p.write_text(json.dumps(res, indent=1))
