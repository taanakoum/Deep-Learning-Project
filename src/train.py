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

def train_model(model, kind, inter, ctx, cfg, ckpt, device="cpu", lr=None, log=print, optim="adamw"):
    """kind in {'neumf','bpr'}. Early stop on val NDCG@10; checkpoints each epoch."""
    t = cfg["training"]; thr = cfg["data"]["positive_rating_threshold"]
    set_seed(cfg["seed"]); rng = np.random.RandomState(cfg["seed"])
    tr = inter[inter.split == "train"]; pos = tr[tr.rating >= thr]
    pu, pi = pos.u.values, pos.i.values
    sampler = NegSampler(tr, ctx.n_items)
    model.to(device)
    opt = (torch.optim.SGD(model.parameters(), lr=lr or t["learning_rate"]) if optim == "sgd" else
           torch.optim.AdamW(model.parameters(), lr=lr or t["learning_rate"], weight_decay=t["weight_decay"]))
    K, B = t["negatives_per_positive"], t["batch_size"]
    best, bad, hist = -1, 0, []
    Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
    for ep in range(t["epochs"]):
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
            else:
                loss = F.softplus(model(u, neg) - model(u, i).unsqueeze(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        r = eval_relevance(model, ctx, "val", cfg["evaluation"]["top_k"], device)
        hist.append(dict(epoch=ep + 1, loss=tot / nb, val_ndcg=r["ndcg"], val_recall=r["recall"], sec=time.time() - t0))
        log(hist[-1])
        if r["ndcg"] > best:
            best, bad = r["ndcg"], 0; torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= t["early_stopping_patience"]: break
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return hist
