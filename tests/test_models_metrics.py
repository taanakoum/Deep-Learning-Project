import sys; sys.path.insert(0, "src")
import numpy as np, torch
from models import *; from metrics import *
N, M = 7000, 10000
m = NeuMF(N, M)
assert n_params(m) == 48 * (N + M) + 2769, n_params(m)
assert n_params(BPRMF(N, M)) == 16 * (N + M)
u = torch.randint(0, N, (3072,)); i = torch.randint(0, M, (3072,))
assert m.encode(u, i).shape == (3072, 24) and m(u, i).shape == (3072,)
b = BPRMF(N, M); assert b(u[:1024], torch.randint(0, M, (1024, 2))).shape == (1024, 2) and b(u[:1024], i[:1024]).shape == (1024,)
# metrics
sc = np.array([[0.9, 0.8, 0.1, 0.0]]); mask = np.ones_like(sc, bool)
r, top = relevance_metrics(sc, mask, [np.array([0])], k=2); assert r["ndcg"] == 1 and r["recall"] == 1
r, _ = relevance_metrics(sc, mask, [np.array([1])], k=2); assert abs(r["ndcg"] - 1 / np.log2(3)) < 1e-9
r, _ = relevance_metrics(sc, mask, [np.array([3])], k=2); assert r["hr"] == 0
v, n = survey_ndcg([1, 1, 1, 2, 2], [.9, .5, .1, .3, .2], [0, 1, 0, 0, 0], 3)
assert n == 1 and abs(v - 1 / np.log2(3)) < 1e-9
g = np.eye(3); assert abs(ild(np.array([[0, 1, 2]]), g) - 1) < 1e-9
print("ALL OK")
