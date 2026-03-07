from typing import Sequence, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class DiffusionPreEncoder(nn.Module):
    def __init__(self, K: int = 2):
        super().__init__()
        assert K >= 0
        self.K = K
        self.logits = nn.Parameter(torch.zeros(K + 1))

    def forward(self, X: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        betas = torch.softmax(self.logits, dim=0)
        out   = betas[0] * X
        Xk    = X
        for k in range(1, self.K + 1):
            Xk = A_hat @ Xk
            out = out + betas[k] * Xk
        return out


class LocalGCN(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, K: int = 2, dropout: float = 0.2):
        super().__init__()
        self.K = K
        self.linear = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        H = X
        for _ in range(self.K):
            H = A_hat @ H
        H = self.linear(self.dropout(H))
        return H


class GraphTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.2, use_degree_gate: bool = True):
        super().__init__()
        self.use_degree_gate = use_degree_gate
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.ffn  = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        if use_degree_gate:
            self.deg_gate = nn.Sequential(
                nn.Linear(1, dim),
                nn.ReLU(inplace=True),
                nn.Linear(dim, dim),
                nn.Sigmoid()
            )
        else:
            self.deg_gate = None

    def forward(self, X: torch.Tensor, A_hat: Optional[torch.Tensor] = None) -> torch.Tensor:
        Q = K = V = X.unsqueeze(0)
        attn_out, _ = self.attn(Q, K, V)
        X = self.norm1(X + attn_out.squeeze(0))
        X = self.norm2(X + self.ffn(X))

        if self.use_degree_gate and (A_hat is not None):
            deg = (A_hat > 0).float().sum(dim=1, keepdim=True) + 1.0
            g   = self.deg_gate(torch.log(deg))
            X   = g * X + (1.0 - g) * X.mean(dim=0, keepdim=True)
        return X


class GatedFusion(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

    def forward(self, local_emb: torch.Tensor, global_emb: torch.Tensor) -> torch.Tensor:
        g = self.net(torch.cat([local_emb, global_emb], dim=-1))
        return g * local_emb + (1.0 - g) * global_emb


class BilinearClassifier(nn.Module):
    def __init__(self, dim: int, bias: bool = True):
        super().__init__()
        self.bilin = nn.Bilinear(dim, dim, 1, bias=bias)

    def forward(self, zd: torch.Tensor, zm: torch.Tensor) -> torch.Tensor:
        return self.bilin(zd, zm).squeeze(-1)


class LGFPairModel(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: Sequence[int] = (256, 128),
        dropout: float = 0.2,
        fusion_dim: int = 128,
        heads: int = 4,
        K_local: int = 2,
        use_dpe: bool = True,
        use_gcf: bool = True
    ):
        super().__init__()
        self.use_dpe = use_dpe
        self.use_gcf = use_gcf

        self.input_proj = nn.Linear(in_dim, fusion_dim)

        self.pre = DiffusionPreEncoder(K=2) if use_dpe else nn.Identity()

        self.local  = LocalGCN(fusion_dim, fusion_dim, K=K_local, dropout=dropout)
        self.global_block = GraphTransformerBlock(dim=fusion_dim, num_heads=heads, dropout=dropout, use_degree_gate=True)

        if use_gcf:
            self.fusion = GatedFusion(fusion_dim)
            self.fuse_linear = None
        else:
            self.fusion = None
            self.fuse_linear = nn.Sequential(nn.Linear(fusion_dim * 2, fusion_dim), nn.ReLU(inplace=True))

        self.scorer = BilinearClassifier(fusion_dim, bias=True)

        self.A_hat: Optional[torch.Tensor] = None

    def set_graph(self, A_hat: torch.Tensor):
        self.A_hat = A_hat

    def _fuse(self, local_emb: torch.Tensor, global_emb: torch.Tensor) -> torch.Tensor:
        if self.fusion is not None:
            return self.fusion(local_emb, global_emb)
        else:
            return self.fuse_linear(torch.cat([local_emb, global_emb], dim=-1))

    def forward(self, dis_idx: torch.Tensor, mir_idx: torch.Tensor, lpe: torch.Tensor) -> torch.Tensor:
        assert self.A_hat is not None, "Please call set_graph(A_hat) before forward."
        Z = self.input_proj(lpe)
        Z = self.pre(Z, self.A_hat)
        local_emb  = self.local(Z, self.A_hat)
        global_emb = self.global_block(Z, self.A_hat)
        fused = self._fuse(local_emb, global_emb)
        zd = fused[dis_idx.long()]
        zm = fused[mir_idx.long()]
        logits = self.scorer(zd, zm)
        return logits