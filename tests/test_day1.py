"""Day-1 tests: frozen-backbone invariance, leakage invariants on the processed data, analysis helpers."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, torch
from models import NeuMF
from serrec import encode_pairs, fit_head_lbfgs
from analysis import percentile_rank, logit_cluster, derangement, knn_distance, pareto_front
torch.manual_seed(0)
# ---- freezing / relevance invariance: training the serendipity head must not change the backbone or its relevance scores
m = NeuMF(40, 50, 8, 16); m.eval()
for p in m.parameters(): p.requires_grad = False
before = {k: v.clone() for k, v in m.state_dict().items()}; u, i = torch.randint(0, 40, (300,)), torch.randint(0, 50, (300,))
with torch.no_grad(): r0 = m(u, i).clone()
Z = encode_pairs(m, u, i); y = (torch.rand(300) < 0.2).numpy().astype(float)
for pw in ("sqrt", "inverse", "none"): h = fit_head_lbfgs(Z, y, np.ones(300, bool), 1.0, pos_weight=pw); assert torch.isfinite(h.lin.weight).all()
assert all(torch.equal(before[k], v) for k, v in m.state_dict().items()), "backbone parameters changed"
with torch.no_grad(): assert (m(u, i) - r0).abs().max() < 1e-6, "relevance output changed"
assert sum(p.numel() for p in h.lin.parameters()) == Z.shape[1] + 1
# ---- analysis helpers
R = np.array([[1., 2., 3., 4.]]); M_ = np.ones_like(R, bool)
assert np.allclose(percentile_rank(R, M_, [0, 0], [3, 0]), [0.75, 0.0])
us = np.arange(10); d = derangement(us); assert sorted(d) == list(us) and (d != us).all()
inter = pd.DataFrame(dict(u=[0, 0], i=[0, 1], rating=[5, 5], timestamp=[0, 1], split=["train", "train"]))
E = np.array([[1, 0], [0.9, 0.1], [-1, 0], [0, 1]], np.float32); D = knn_distance(np.array([0, 1]), inter, E, k=1)
assert D[0, 0] < 1e-6 and D[0, 1] < 1e-6 and D[0, 2] > 0.99 and np.isnan(D[1]).all()
assert pareto_front({"a": (1, 1), "b": (2, 0.5), "c": (0.5, 0.5)}) == ["a", "b"]
rng = np.random.RandomState(0); x = rng.randn(2000, 2); yy = (rng.rand(2000) < 1 / (1 + np.exp(-(1.5 * x[:, 0])))).astype(int)
r = logit_cluster(x, yy, np.arange(2000) // 10, ["x0", "x1"], nb=100)
assert r["x0"]["ci"][0] > 0.5 and r["x1"]["ci"][0] < 0 < r["x1"]["ci"][1] and r["auroc"] > 0.7
# ---- leakage invariants on the processed data (skipped if not prepared)
try:
    from data import load_processed; from utils import load_config; from evaluation import EvalContext
    cfg = load_config(); inter, a, _ = load_processed()
except Exception as e:
    print("leakage checks skipped:", e); inter = None
if inter is not None:
    tc, vc = (pd.Timestamp(cfg["data"][k]).timestamp() for k in ("train_cutoff", "validation_cutoff"))
    ts = inter.timestamp.astype("int64"); ts = ts / 1e3 if ts.max() > 1e11 else ts   # stored in milliseconds
    assert ts[inter.split == "train"].max() < tc <= ts[inter.split == "val"].min() and ts[inter.split == "val"].max() < vc <= ts[inter.split == "test"].min()
    assert not set(zip(a.u, a.i)) & set(zip(inter.u, inter.i)), "survey pairs leak into interactions"
    N, M = int(inter.u.max()) + 1, int(inter.i.max()) + 1; ctx = EvalContext(inter, N, M, cfg)
    for s in ("val", "test"):
        us_ = ctx.users[s][:200]; mk = ctx.mask(s, us_)
        assert all(mk[r, t].all() for r, t in enumerate(ctx.targets(s, us_))), "target in history"
print("day1 tests OK")
