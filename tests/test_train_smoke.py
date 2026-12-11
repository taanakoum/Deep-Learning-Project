import sys; sys.path.insert(0, "src")
from utils import *; from data import load_processed
from evaluation import EvalContext; from models import *; from train import *
import copy
cfg = load_config(); cfg["training"]["epochs"] = 1
inter, a, mv = load_processed(); N, M = inter.u.max() + 1, inter.i.max() + 1
ctx = EvalContext(inter, N, M, cfg)
print("val users", len(ctx.users["val"]), "test users", len(ctx.users["test"]))
# negatives never observed
s = NegSampler(inter[inter.split == "train"], M); neg = s.sample(inter.u.values[:5000], 2, np.random.RandomState(0))
assert not np.isin(inter.u.values[:5000, None].astype(np.int64) * M + neg, s.keys).any()
# popularity sanity (non-trivial reference)
cnt = np.bincount(inter[(inter.split == "train") & (inter.rating >= 3.5)].i, minlength=M).astype(float)
from metrics import relevance_metrics
S = np.tile(cnt, (len(ctx.users["val"]), 1)); print("POP val", relevance_metrics(S, ctx.mask("val", ctx.users["val"]), ctx.targets("val", ctx.users["val"]))[0])
h = train_model(NeuMF(N, M), "neumf", inter, ctx, cfg, "checkpoints/_smoke.pt"); print(h)
