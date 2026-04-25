"""
fusion/meta_fusion.py
Five fusion strategies + FUSION_REGISTRY.

Strategies:
  concat      — simple concatenation + linear projection
  attention   — softmax attention gate (meta-fusion)
  mean        — unweighted mean
  transformer — single Transformer encoder block
  combined    — attention gate + Transformer (RECOMMENDED)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════════
# 1. Concatenation Fusion
# ═══════════════════════════════════════════════════════════════════════════
class ConcatFusion(nn.Module):
    def __init__(self, latent_dim: int, n_views: int = 4):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(latent_dim * n_views, latent_dim * 2),
            nn.ReLU(),
            nn.Linear(latent_dim * 2, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, zs: list[torch.Tensor]):
        cat     = torch.cat(zs, dim=-1)
        zf      = self.proj(cat)
        weights = torch.ones(len(zs), device=zs[0].device) / len(zs)
        return zf, weights.unsqueeze(0).expand(zs[0].shape[0], -1)


# ═══════════════════════════════════════════════════════════════════════════
# 2. Attention (Meta-Fusion) Gate
# ═══════════════════════════════════════════════════════════════════════════
class AttentionFusion(nn.Module):
    """Soft attention gate: zf = Σ aᵢ·zᵢ, aᵢ = softmax(MLP([z1;..;zn]))."""

    def __init__(self, latent_dim: int, n_views: int = 4):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(latent_dim * n_views, latent_dim),
            nn.Tanh(),
            nn.Linear(latent_dim, n_views),
        )

    def forward(self, zs: list[torch.Tensor]):
        cat     = torch.cat(zs, dim=-1)            # (B, D*n)
        logits  = self.gate(cat)                    # (B, n)
        weights = F.softmax(logits, dim=-1)         # (B, n)
        stack   = torch.stack(zs, dim=1)           # (B, n, D)
        zf      = (weights.unsqueeze(-1) * stack).sum(dim=1)  # (B, D)
        return zf, weights


# ═══════════════════════════════════════════════════════════════════════════
# 3. Mean Fusion
# ═══════════════════════════════════════════════════════════════════════════
class MeanFusion(nn.Module):
    def __init__(self, latent_dim: int, n_views: int = 4):
        super().__init__()

    def forward(self, zs: list[torch.Tensor]):
        zf      = torch.stack(zs, dim=0).mean(dim=0)
        n       = len(zs)
        weights = torch.ones(zs[0].shape[0], n, device=zs[0].device) / n
        return zf, weights


# ═══════════════════════════════════════════════════════════════════════════
# 4. Transformer Fusion
# ═══════════════════════════════════════════════════════════════════════════
class TransformerFusion(nn.Module):
    """Single Transformer encoder block over the n_views tokens."""

    def __init__(self, latent_dim: int, n_views: int = 4,
                 nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        # make latent_dim divisible by nhead
        nhead = max(1, min(nhead, latent_dim))
        while latent_dim % nhead != 0:
            nhead -= 1
        self.encoder = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=nhead,
            dim_feedforward=latent_dim * 2,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, latent_dim))
        self.norm      = nn.LayerNorm(latent_dim)

    def forward(self, zs: list[torch.Tensor]):
        B       = zs[0].shape[0]
        tokens  = torch.stack(zs, dim=1)                     # (B, n, D)
        cls     = self.cls_token.expand(B, -1, -1)           # (B, 1, D)
        seq     = torch.cat([cls, tokens], dim=1)            # (B, n+1, D)
        out     = self.encoder(seq)                           # (B, n+1, D)
        zf      = self.norm(out[:, 0])                        # CLS token
        # approximate attention weights from similarity to CLS
        sims    = F.cosine_similarity(out[:, 1:], zf.unsqueeze(1), dim=-1)
        weights = F.softmax(sims, dim=-1)
        return zf, weights


# ═══════════════════════════════════════════════════════════════════════════
# 5. Combined  —  Attention Gate + Transformer  (RECOMMENDED)
# ═══════════════════════════════════════════════════════════════════════════
class CombinedFusion(nn.Module):
    def __init__(self, latent_dim: int, n_views: int = 4):
        super().__init__()
        self.attn = AttentionFusion(latent_dim, n_views)
        self.tf   = TransformerFusion(latent_dim, n_views)
        self.mix  = nn.Parameter(torch.tensor(0.5))          # learnable blend

    def forward(self, zs: list[torch.Tensor]):
        zf_attn, w_attn = self.attn(zs)
        zf_tf,   w_tf   = self.tf(zs)
        alpha = torch.sigmoid(self.mix)
        zf    = alpha * zf_attn + (1 - alpha) * zf_tf
        w     = alpha * w_attn  + (1 - alpha) * w_tf
        return zf, w


# ═══════════════════════════════════════════════════════════════════════════
# Registry + factory
# ═══════════════════════════════════════════════════════════════════════════
FUSION_REGISTRY = {
    "concat":      ConcatFusion,
    "attention":   AttentionFusion,
    "mean":        MeanFusion,
    "transformer": TransformerFusion,
    "combined":    CombinedFusion,
}


def build_fusion(strategy: str, latent_dim: int, n_views: int = 4) -> nn.Module:
    if strategy not in FUSION_REGISTRY:
        raise ValueError(f"Unknown fusion strategy '{strategy}'. "
                         f"Choose from: {list(FUSION_REGISTRY.keys())}")
    return FUSION_REGISTRY[strategy](latent_dim, n_views)
