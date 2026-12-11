import numpy as np, torch, torch.nn as nn
from sklearn.metrics import average_precision_score
from utils import set_seed

class SerHead(nn.Module):
    """Linear 24->1 (25 trainable params) on frozen, train-standardised NeuMF features."""
    def __init__(self, mu, sd, d=24):
        super().__init__()
        self.register_buffer("mu", mu); self.register_buffer("sd", sd)
        self.lin = nn.Linear(d, 1)
    def forward(self, z): return self.lin((z - self.mu) / self.sd).squeeze(-1)

@torch.inference_mode()
def encode_pairs(model, u, i, device="cpu"):
    model.eval()
    return model.encode(torch.as_tensor(u, device=device), torch.as_tensor(i, device=device)).cpu()

def train_head(Z, y, split, cfg, log=None):
    """Z [n,24] float tensor, y [n] 0/1, split array of 'train'/'val'/'test'. Returns head, history."""
    c = cfg["serrec"]; set_seed(cfg["seed"])
    tr, va = split == "train", split == "val"
    mu = Z[tr].mean(0); sd = Z[tr].std(0).clamp_min(1e-6)
    head = SerHead(mu, sd, Z.shape[1])
    yt = torch.as_tensor(y, dtype=torch.float32)
    npos = yt[tr].sum(); pw = torch.sqrt((tr.sum() - npos) / npos.clamp_min(1)).reshape(1)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(head.lin.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"])
    Ztr, ytr = Z[tr], yt[tr]; best, bad, best_state, hist = -1, 0, None, []
    for ep in range(c["epochs"]):
        perm = torch.randperm(len(Ztr))
        for a in range(0, len(perm), c["batch_size"]):
            idx = perm[a:a + c["batch_size"]]
            loss = crit(head(Ztr[idx]), ytr[idx]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            ap = average_precision_score(y[va], head(Z[va]).numpy())
            tl = crit(head(Ztr), ytr).item()
        hist.append(dict(epoch=ep + 1, train_loss=tl, val_ap=ap))
        if ap > best: best, bad = ap, 0; best_state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= c["early_stopping_patience"]: break
    head.load_state_dict(best_state)
    return head, hist, float(pw)

def fit_head_lbfgs(Z, y, train_mask, l2, pos_weight="sqrt"):
    """Converged L2-regularised logistic head, full-batch LBFGS. pos_weight from TRAIN rows only:
    'sqrt' (default, sqrt inverse frequency) | 'inverse' (neg/pos) | 'none' (1)."""
    mu = Z[train_mask].mean(0); sd = Z[train_mask].std(0).clamp_min(1e-6)
    head = SerHead(mu, sd, Z.shape[1]); nn.init.zeros_(head.lin.weight); nn.init.zeros_(head.lin.bias)
    X, yt = Z[train_mask], torch.as_tensor(y, dtype=torch.float32)[train_mask]
    ratio = (len(yt) - yt.sum()) / yt.sum().clamp_min(1)
    pw = {"sqrt": torch.sqrt(ratio), "inverse": ratio, "none": torch.ones(())}[pos_weight].reshape(1)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.LBFGS(head.lin.parameters(), lr=1, max_iter=500, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = crit(head(X), yt) + l2 * (head.lin.weight ** 2).sum(); l.backward(); return l
    opt.step(closure)
    return head
