import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from utils import ROOT, set_seed
from evaluation import eval_relevance

class NegSampler:
    def __init__(self, inter_train, n_items):
        self.n_items = n_items
        self.keys = np.unique(inter_train.u.values.astype(np.int64) * n_items + inter_train.i.values)
    def sample(self, users, k, rng):
        neg = rng.randint(0, self.n_items, size=(len(users), k))
        for _ in range(20):
            key = users[:, None].astype(np.int64) * self.n_items + neg
            bad = np.isin(key, self.keys)
            if not bad.any(): break
            neg[bad] = rng.randint(0, self.n_items, size=bad.sum())
        return neg

def emb_l2(model, u, items):
    """Mean squared norm of the embedding rows used in the batch (per-batch L2, as in Rendle et al. 2020)."""
    if hasattr(model, "P"):
        return (model.P(u) ** 2).sum(-1).mean() + (model.Q(items) ** 2).sum(-1).mean()
    tabs = [(model.user_gmf, u), (model.item_gmf, items), (model.user_mlp, u), (model.item_mlp, items)]
    return sum((e(x) ** 2).sum(-1).mean() for e, x in tabs)

def train_model(model, kind, inter, ctx, cfg, ckpt, device="cpu", lr=None, log=print, optim="adamw",
                K=None, l2=None, epochs=None, patience=None, refit_epochs=None):
    """kind in {'neumf','bpr'}. Early stop on val NDCG@10; checkpoints each epoch.
    l2: explicit per-batch embedding L2 (then Adam with no weight decay); None keeps AdamW(weight_decay).
    refit_epochs: train on train+val for exactly this many epochs, no validation (for final test evaluation)."""
    t = cfg["training"]; thr = cfg["data"]["positive_rating_threshold"]
    set_seed(cfg["seed"]); rng = np.random.RandomState(cfg["seed"])
    tr = inter[inter.split.isin(["train", "val"])] if refit_epochs else inter[inter.split == "train"]
    pos = tr[tr.rating >= thr]
    pu, pi = pos.u.values, pos.i.values
    sampler = NegSampler(tr, ctx.n_items)
    model.to(device)
    if optim == "sgd": opt = torch.optim.SGD(model.parameters(), lr=lr or t["learning_rate"])
    elif l2 is not None: opt = torch.optim.Adam(model.parameters(), lr=lr or t["learning_rate"])
    else: opt = torch.optim.AdamW(model.parameters(), lr=lr or t["learning_rate"], weight_decay=t["weight_decay"])
    K = K or t["negatives_per_positive"]; B = t["batch_size"]
    n_ep = refit_epochs or epochs or t["epochs"]; pat = patience or t["early_stopping_patience"]
    best, bad, hist = -1, 0, []
    Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
    for ep in range(n_ep):
        model.train(); t0 = time.time()
        perm = rng.permutation(len(pu)); neg_all = sampler.sample(pu[perm], K, rng)
        tot, nb = 0.0, 0
        for a in range(0, len(perm), B):
            idx = perm[a:a + B]; neg = torch.as_tensor(neg_all[a:a + B], device=device)
            u = torch.as_tensor(pu[idx], device=device); i = torch.as_tensor(pi[idx], device=device)
            if kind == "neumf":
                uu = torch.cat([u, u.repeat_interleave(K)]); ii = torch.cat([i, neg.reshape(-1)])
                y = torch.cat([torch.ones(len(u)), torch.zeros(len(u) * K)]).to(device)
                loss = F.binary_cross_entropy_with_logits(model(uu, ii), y)
                if l2: loss = loss + l2 * emb_l2(model, uu, ii)
            else:
                loss = F.softplus(model(u, neg) - model(u, i).unsqueeze(1)).mean()
                if l2: loss = loss + l2 * emb_l2(model, u, torch.cat([i, neg.reshape(-1)]))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        if refit_epochs:
            hist.append(dict(epoch=ep + 1, loss=tot / nb, sec=time.time() - t0)); log(hist[-1]); continue
        r = eval_relevance(model, ctx, "val", cfg["evaluation"]["top_k"], device)
        hist.append(dict(epoch=ep + 1, loss=tot / nb, val_ndcg=r["ndcg"], val_recall=r["recall"], sec=time.time() - t0))
        log(hist[-1])
        if r["ndcg"] > best:
            best, bad = r["ndcg"], 0; torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= pat: break
    if refit_epochs: torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return hist
