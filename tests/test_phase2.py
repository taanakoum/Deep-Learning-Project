import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, torch
from models import NeuMF, neumf_from_pretrained
from exploration import cooc_surprisal
from survey_eval import ListEval
# pretrain blend
g, m = NeuMF(50, 60, mode="gmf"), NeuMF(50, 60, mode="mlp"); n = neumf_from_pretrained(g, m, 50, 60)
for x in (g, m, n): x.eval()
u, i = torch.tensor([3, 4]), torch.tensor([5, 6])
assert torch.allclose(n(u, i), 0.5 * g(u, i) + 0.5 * m(u, i), atol=1e-6)
assert torch.equal(n.user_gmf.weight, g.user_gmf.weight) and torch.equal(n.item_mlp.weight, m.item_mlp.weight)
# cooc surprisal: ordering, finite, no self-leak
inter = pd.DataFrame(dict(u=[0, 1, 1, 2, 2, 3], i=[0, 0, 1, 0, 1, 2], rating=[5] * 6, timestamp=range(6), split=["train"] * 6))
D = cooc_surprisal(np.array([0]), inter, 4, 4); assert np.isfinite(D).all() and D[0, 1] < D[0, 2] < D[0, 3]
inter2 = pd.concat([inter, pd.DataFrame(dict(u=[0], i=[3], rating=[5], timestamp=[9], split=["train"]))])
D2 = cooc_surprisal(np.array([0]), inter2, 4, 4)   # user0 also likes item3; own co-occurrence must not make item3 'expected'
assert D2[0, 3] > D2[0, 1], D2
# ListEval
L = pd.DataFrame(dict(u=[1, 1, 1, 2, 2], i=[0, 1, 2, 3, 4], y=[0, 1, 0, 1, 0], assumed=0))
E = ListEval(L, ks=(3,)); perfect = L.y.values.astype(float)
assert abs(E.summary(perfect, 3)["ndcg"] - 1) < 1e-9 and 0 < E.rand[3].mean() < 1
print("PHASE2 OK")
