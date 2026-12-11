import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, torch
from models import NeuMF, BPRMF; from train import train_model, emb_l2, NegSampler
# L2 touches the right embeddings: gradient only on rows used
m = BPRMF(10, 20); u = torch.tensor([1]); it = torch.tensor([2, 3]); emb_l2(m, u, it).backward()
assert m.P.weight.grad[1].abs().sum() > 0 and m.P.weight.grad[0].abs().sum() == 0 and m.Q.weight.grad[5].abs().sum() == 0
n = NeuMF(10, 20); emb_l2(n, u, it).backward(); assert n.item_mlp.weight.grad[2].abs().sum() > 0 and n.mlp[0].weight.grad is None
# refit never trains on test rows and negatives exclude train+val
class Ctx: n_items = 6
inter = pd.DataFrame(dict(u=[0, 0, 1, 1, 2], i=[0, 1, 2, 3, 4], rating=[5, 5, 5, 5, 5], timestamp=range(5), split=["train", "val", "train", "test", "val"]))
cfg = dict(seed=0, data=dict(positive_rating_threshold=3.5), training=dict(learning_rate=0.01, weight_decay=0, batch_size=2, negatives_per_positive=1, epochs=1, early_stopping_patience=1))
seen = []
class Spy(BPRMF):
    def forward(self, u, i):
        if i.dim() == 1: seen.extend(zip(u.tolist(), i.tolist()))
        return super().forward(u, i)
train_model(Spy(3, 6), "bpr", inter, Ctx(), cfg, "C:/Users/ali_a/AppData/Local/Temp/claude/s/623666996348/scratchpad/t.pt", log=lambda x: None, refit_epochs=2)
assert (1, 3) not in seen and {(0, 0), (0, 1), (1, 2), (2, 4)} <= set(seen), seen
s = NegSampler(inter[inter.split.isin(["train", "val"])], 6); neg = s.sample(np.array([0] * 200), 3, np.random.RandomState(0))
assert not np.isin(neg, [0, 1]).any()
print("TRAIN OPTIONS OK")
