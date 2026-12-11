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
    def __init__(self, n_users, n_items, d_gmf=16, d_mlp=32, dropout=0.1):
        super().__init__()
        self.user_gmf = nn.Embedding(n_users, d_gmf); self.item_gmf = nn.Embedding(n_items, d_gmf)
        self.user_mlp = nn.Embedding(n_users, d_mlp); self.item_mlp = nn.Embedding(n_items, d_mlp)
        self.mlp = nn.Sequential(
            nn.Linear(2 * d_mlp, d_mlp), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_mlp, d_mlp // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_mlp // 2, d_mlp // 4), nn.ReLU())
        self.feature_dim = d_gmf + d_mlp // 4
        self.relevance_head = nn.Linear(self.feature_dim, 1)
        for e in (self.user_gmf, self.item_gmf, self.user_mlp, self.item_mlp):
            nn.init.normal_(e.weight, std=0.01)
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.relevance_head.weight); nn.init.zeros_(self.relevance_head.bias)

    def encode(self, u, i):
        """Fused representation z_ui [N, feature_dim]; u,i are flat [N]."""
        zg = self.user_gmf(u) * self.item_gmf(i)
        zm = self.mlp(torch.cat([self.user_mlp(u), self.item_mlp(i)], -1))
        return torch.cat([zg, zm], -1)

    def forward(self, u, i):
        """Relevance logits. u [N], i [N]."""
        return self.relevance_head(self.encode(u, i)).squeeze(-1)

def n_params(m, trainable=True):
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable)
