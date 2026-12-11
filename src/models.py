import torch, torch.nn as nn

class BPRMF(nn.Module):
    def __init__(self, n_users, n_items, dim=16):
        super().__init__()
        self.P = nn.Embedding(n_users, dim); self.Q = nn.Embedding(n_items, dim)
        nn.init.normal_(self.P.weight, std=0.1); nn.init.normal_(self.Q.weight, std=0.1)
    def forward(self, u, i):  # u [B], i [B] or [B,K]
        p = self.P(u)
        q = self.Q(i)
        return (p.unsqueeze(1) * q).sum(-1) if q.dim() == 3 else (p * q).sum(-1)

class NeuMF(nn.Module):
    def __init__(self, n_users, n_items, d_gmf=16, d_mlp=32, dropout=0.1, mode="both"):
        super().__init__()
        self.mode = mode  # 'both' (NeuMF), 'gmf' or 'mlp' (for pretraining, He et al. 2017)
        self.user_gmf = nn.Embedding(n_users, d_gmf); self.item_gmf = nn.Embedding(n_items, d_gmf)
        self.user_mlp = nn.Embedding(n_users, d_mlp); self.item_mlp = nn.Embedding(n_items, d_mlp)
        self.mlp = nn.Sequential(
            nn.Linear(2 * d_mlp, d_mlp), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_mlp, d_mlp // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_mlp // 2, d_mlp // 4), nn.ReLU())
        self.feature_dim = {"both": d_gmf + d_mlp // 4, "gmf": d_gmf, "mlp": d_mlp // 4}[mode]
        self.relevance_head = nn.Linear(self.feature_dim, 1)
        for e in (self.user_gmf, self.item_gmf, self.user_mlp, self.item_mlp):
            nn.init.normal_(e.weight, std=0.1)
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.relevance_head.weight); nn.init.zeros_(self.relevance_head.bias)

    def encode(self, u, i):
        """Fused representation z_ui [N, feature_dim]; u,i are flat [N]."""
        if self.mode != "mlp": zg = self.user_gmf(u) * self.item_gmf(i)
        if self.mode != "gmf": zm = self.mlp(torch.cat([self.user_mlp(u), self.item_mlp(i)], -1))
        return zg if self.mode == "gmf" else zm if self.mode == "mlp" else torch.cat([zg, zm], -1)

    def forward(self, u, i):
        """Relevance logits. u [N], i [N]."""
        return self.relevance_head(self.encode(u, i)).squeeze(-1)

def n_params(m, trainable=True):
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable)

def neumf_from_pretrained(gmf, mlp, n_users, n_items, d_gmf=16, d_mlp=32, dropout=0.1, alpha=0.5):
    """He et al. 2017 NeuMF-pre: copy GMF/MLP weights; head = [alpha*w_gmf, (1-alpha)*w_mlp], bias blended."""
    m = NeuMF(n_users, n_items, d_gmf, d_mlp, dropout)
    sd = {k: v for k, v in gmf.state_dict().items() if k.startswith(("user_gmf", "item_gmf"))}
    sd.update({k: v for k, v in mlp.state_dict().items() if k.startswith(("user_mlp", "item_mlp", "mlp."))})
    m.load_state_dict(sd, strict=False)
    with torch.no_grad():
        m.relevance_head.weight.copy_(torch.cat([alpha * gmf.relevance_head.weight, (1 - alpha) * mlp.relevance_head.weight], 1))
        m.relevance_head.bias.copy_(alpha * gmf.relevance_head.bias + (1 - alpha) * mlp.relevance_head.bias)
    return m
