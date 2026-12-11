import numpy as np, torch, scipy.sparse as sp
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
            cand = np.array([u for u in range(n_users) if self._targets(s, u).size > 0])
            self.users[s] = np.sort(rng.choice(cand, size=min(k, len(cand)), replace=False))
    def _targets(self, s, u):
        row = self.liked[s][u].indices
        return row[~self.seen[s][u].toarray()[0][row]] if len(row) else row
    def targets(self, s, users):
        return [self._targets(s, u) for u in users]
    def mask(self, s, users):
        return ~self.seen[s][users].toarray()

@torch.inference_mode()
def score_matrix(model, users, n_items, ub=16, ib=1024, device="cpu"):
    """Dense [U,M] relevance logits via blocked scoring."""
    model.eval(); out = np.zeros((len(users), n_items), np.float32)
    items = torch.arange(n_items, device=device)
    for a in range(0, len(users), ub):
        ub_u = torch.as_tensor(users[a:a + ub], device=device)
        for b in range(0, n_items, ib):
            it = items[b:b + ib]
            uu = ub_u.repeat_interleave(len(it)); ii = it.repeat(len(ub_u))
            out[a:a + len(ub_u), b:b + len(it)] = model(uu, ii).view(len(ub_u), len(it)).cpu().numpy()
    return out

def eval_relevance(model, ctx, split, k=10, device="cpu", return_all=False):
    users = ctx.users[split]
    S = score_matrix(model, users, ctx.n_items, device=device)
    r, top = relevance_metrics(S, ctx.mask(split, users), ctx.targets(split, users), k)
    return (r, top, S) if return_all else r
