import numpy as np, torch, scipy.sparse as sp
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
from metrics import relevance_metrics

class EvalContext:
    """Per-split targets (liked, rating>=thr, unseen) and eligible masks; fixed user samples."""
    def __init__(self, inter, n_users, n_items, cfg):
        self.n_users, self.n_items = n_users, n_items
        thr = cfg["data"]["positive_rating_threshold"]; ev = cfg["evaluation"]; rng = np.random.RandomState(cfg["seed"])
        tr = inter[inter.split == "train"]; va = inter[inter.split == "val"]; te = inter[inter.split == "test"]
        mk = lambda d: sp.csr_matrix((np.ones(len(d), bool), (d.u.values, d.i.values)), shape=(n_users, n_items))
        self.seen_train = mk(tr); self.seen_val = self.seen_train + mk(va)
        self.liked = {"val": mk(va[va.rating >= thr]), "test": mk(te[te.rating >= thr])}
        self.seen = {"val": self.seen_train, "test": self.seen_val}
        self.users = {}
        for s, k in (("val", ev["validation_users"]), ("test", ev["test_users"])):
            unseen_liked = self.liked[s] - self.liked[s].multiply(self.seen[s])
            cand = np.where(np.diff(unseen_liked.tocsr().indptr) > 0)[0]
            self.users[s] = np.sort(rng.choice(cand, size=min(k, len(cand)), replace=False))
    def _targets(self, s, u):
        row = self.liked[s][u].indices
        return np.setdiff1d(row, self.seen[s][u].indices, assume_unique=True) if len(row) else row
    def targets(self, s, users):
        return [self._targets(s, u) for u in users]
    def mask(self, s, users):
        return ~self.seen[s][users].toarray()

@torch.inference_mode()
def score_matrix(model, users, n_items, ub=16, ib=1024, device=None):
    """Dense [U,M] relevance logits via blocked scoring (GPU if available; model is returned to its original device)."""
    device = device or DEVICE; home = next(model.parameters()).device; model.to(device)
    if device == "cuda": ub, ib = 64, 8192
    model.eval(); out = np.zeros((len(users), n_items), np.float32)
    items = torch.arange(n_items, device=device)
    for a in range(0, len(users), ub):
        ub_u = torch.as_tensor(users[a:a + ub], device=device)
        for b in range(0, n_items, ib):
            it = items[b:b + ib]
            uu = ub_u.repeat_interleave(len(it)); ii = it.repeat(len(ub_u))
            out[a:a + len(ub_u), b:b + len(it)] = model(uu, ii).view(len(ub_u), len(it)).cpu().numpy()
    model.to(home); return out

def eval_relevance(model, ctx, split, k=10, device=None, return_all=False):
    users = ctx.users[split]
    S = score_matrix(model, users, ctx.n_items, device=device)
    r, top = relevance_metrics(S, ctx.mask(split, users), ctx.targets(split, users), k)
    return (r, top, S) if return_all else r

@torch.inference_mode()
def eval_sampled(model, inter, ctx, split, n_neg=100, k=10, seed=0, device=None, max_users=None, thr=3.5):
    """Sampled protocol (He et al. 2017) on the global-timeline split: for every user with a liked, previously unseen item
    in `split`, rank the most recent such item against n_neg items the user never interacted with (any split)."""
    rng = np.random.RandomState(seed); M = ctx.n_items
    held = inter[(inter.split == split) & (inter.rating >= thr)].sort_values("timestamp")
    seen = ctx.seen[split].tocsr(); last = held.groupby("u").i.apply(lambda x: x.values[::-1])
    users, tgt = [], []
    for u, its in last.items():
        s_ = seen[u].indices
        for i in its:
            if i not in s_: users.append(u); tgt.append(i); break
    users, tgt = np.array(users), np.array(tgt)
    if max_users and len(users) > max_users:
        sel = np.sort(rng.choice(len(users), max_users, replace=False)); users, tgt = users[sel], tgt[sel]
    keys = np.unique(inter.u.values.astype(np.int64) * M + inter.i.values)
    neg = rng.randint(0, M, size=(len(users), n_neg))
    for _ in range(50):
        kk = users[:, None].astype(np.int64) * M + neg; p_ = np.searchsorted(keys, kk); bad = keys[np.minimum(p_, len(keys) - 1)] == kk
        if not bad.any(): break
        neg[bad] = rng.randint(0, M, size=bad.sum())
    device = device or DEVICE; home = next(model.parameters()).device; model.to(device)
    items = np.c_[tgt, neg]; model.eval(); sc = np.zeros(items.shape, np.float32)
    for a in range(0, len(users), 2048):
        uu = torch.as_tensor(np.repeat(users[a:a + 2048], items.shape[1]), device=device); ii = torch.as_tensor(items[a:a + 2048].ravel(), device=device)
        sc[a:a + 2048] = model(uu, ii).view(-1, items.shape[1]).cpu().numpy()
    model.to(home); rank = (sc[:, 1:] > sc[:, :1]).sum(1)
    return dict(hr=float((rank < k).mean()), ndcg=float(np.where(rank < k, 1 / np.log2(rank + 2), 0).mean()), n_users=int(len(users)), n_neg=n_neg)
