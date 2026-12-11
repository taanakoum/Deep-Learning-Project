import json, numpy as np, torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from utils import *; from data import load_processed
from models import NeuMF; from serrec import *
cfg = load_config(); inter, a, mv = load_processed(); N, M = int(inter.u.max()) + 1, int(inter.i.max()) + 1
a = a.reset_index(drop=True); y = a.y_ser.values; sp = a.survey_split.values
def make(seed=None, ckpt=None):
    set_seed(seed if seed is not None else cfg["seed"]); m = NeuMF(N, M, 16, 32, 0.1)
    if ckpt: m.load_state_dict(torch.load(ckpt))
    for p in m.parameters(): p.requires_grad = False
    return m.eval()
res = {}
for name, m in [("pretrained", make(ckpt=ROOT / "checkpoints" / "neumf.pt")), ("random_frozen", make(seed=999))]:
    Z = encode_pairs(m, a.u.values, a.i.values)
    head, hist, pw = train_head(Z, y, sp, cfg)
    with torch.no_grad(): s = head(Z).numpy()
    out = dict(pos_weight=pw, epochs=len(hist), trainable=sum(p.numel() for p in head.parameters() if p.requires_grad))
    for k in ("val", "test"):
        mk = sp == k; out[f"ap_{k}"] = float(average_precision_score(y[mk], s[mk])); out[f"prev_{k}"] = float(y[mk].mean())
        pr, rc, _ = precision_recall_curve(y[mk], s[mk]); out[f"pr_{k}"] = [pr.tolist(), rc.tolist()]
    res[name] = out; torch.save(head.state_dict(), ROOT / "checkpoints" / f"serhead_{name}.pt")
    print(name, {k: v for k, v in out.items() if not k.startswith("pr_")})
(ROOT / "results" / "serrec.json").write_text(json.dumps(res))
