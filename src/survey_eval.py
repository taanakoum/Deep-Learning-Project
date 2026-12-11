"""Survey evaluation helpers: strict (judged-only) and SerRec-style (judged + assumed negatives) lists,
NDCG@k relative to a random-permutation baseline with user-bootstrap CIs."""
import numpy as np, pandas as pd
from metrics import ndcg_at_k_binary

def strict_lists(a):
    return a[["u", "i", "y_ser"]].rename(columns={"y_ser": "y"}).assign(assumed=0).reset_index(drop=True)

def serrec_lists(a, inter, seed=7, n_neg=5):
    rng = np.random.RandomState(seed); users = set(a.u); sp = set(zip(a.u, a.i))
    rows = [dict(u=r.u, i=r.i, y=r.y_ser, assumed=0) for r in a.itertuples()]
    pool = inter[inter.split.isin(["val", "test"]) & inter.u.isin(users)]
    for u, g in pool.groupby("u"):
        c = g.i.values[[(u, i) not in sp for i in g.i.values]]
        for i in rng.choice(c, size=min(n_neg, len(c)), replace=False): rows.append(dict(u=u, i=int(i), y=0, assumed=1))
    return pd.DataFrame(rows).reset_index(drop=True)

class ListEval:
    def __init__(self, L, ks=(3, 10), seed=0, nsh=200):
        self.L, self.ks, self.rng = L, ks, np.random.RandomState(seed)
        self.groups = [(u, g.index.values, g.y.values) for u, g in L.groupby("u") if g.y.sum() > 0]
        self.U = [u for u, _, _ in self.groups]
        self.rand = {k: np.array([np.mean([ndcg_at_k_binary(y[self.rng.permutation(len(y))][:k].astype(float), int(y.sum()), k)
                                           for _ in range(nsh)]) for _, _, y in self.groups]) for k in ks}
    def per_user(self, score, k):
        return np.array([ndcg_at_k_binary(y[np.argsort(-score[ix], kind="stable")][:k].astype(float), int(y.sum()), k) for _, ix, y in self.groups])
    def summary(self, score, k=3, nb=1000):
        score = np.nan_to_num(np.asarray(score, float), nan=np.nanmean(score))
        v = self.per_user(score, k); d = v - self.rand[k]
        b = [d[self.rng.randint(0, len(d), len(d))].mean() for _ in range(nb)]
        return dict(ndcg=float(v.mean()), vs_random=float(d.mean()), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], n=len(d))
