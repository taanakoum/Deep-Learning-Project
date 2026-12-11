"""SerRec transfer head: a linear logistic layer on frozen NeuMF features (backbone never updated)."""
import torch, torch.nn as nn

class SerHead(nn.Module):
    """Linear d->1 (d+1 trainable params) on frozen, train-standardised NeuMF features."""
    def __init__(self, mu, sd, d=24):
        super().__init__()
        self.register_buffer("mu", mu); self.register_buffer("sd", sd)
        self.lin = nn.Linear(d, 1)
    def forward(self, z): return self.lin((z - self.mu) / self.sd).squeeze(-1)

@torch.inference_mode()
def encode_pairs(model, u, i, device="cpu"):
    model.eval()
    return model.encode(torch.as_tensor(u, device=device), torch.as_tensor(i, device=device)).cpu()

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
