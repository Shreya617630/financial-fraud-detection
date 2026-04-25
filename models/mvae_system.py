"""
models/mvae_system.py
Full Multi-View Autoencoder system + composite loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders import (
    VAEEncoder, VAEDecoder,
    BiGRUEncoder, BiGRUDecoder,
    RelationalEncoder, RelationalDecoder,
    SparseEncoder, SparseDecoder,
)
from fusion.meta_fusion import build_fusion


class MultiViewAutoencoder(nn.Module):
    """
    Multi-View Autoencoder for financial anomaly detection.

    Four parallel encoders produce latent codes z1..z4.
    A meta-fusion gate combines them into zf.
    Four decoders reconstruct the original views.
    An anomaly head outputs a fraud logit.
    """

    def __init__(
        self,
        tabular_dim:     int   = 64,
        seq_len:         int   = 10,
        seq_features:    int   = 8,
        node_feat_dim:   int   = 32,
        ctx_dim:         int   = 32,
        latent_dim:      int   = 128,
        fusion_strategy: str   = "combined",
        kl_beta:         float = 1.0,
        lambda_cons:     float = 0.1,
        lambda_sparse:   float = 0.01,
    ):
        super().__init__()
        self.latent_dim    = latent_dim
        self.kl_beta       = kl_beta
        self.lambda_cons   = lambda_cons
        self.lambda_sparse = lambda_sparse

        # ── Encoders ────────────────────────────────────────────────────
        self.enc1 = VAEEncoder(tabular_dim,   latent_dim)
        self.enc2 = BiGRUEncoder(seq_features, latent_dim)
        self.enc3 = RelationalEncoder(node_feat_dim, latent_dim)
        self.enc4 = SparseEncoder(ctx_dim,    latent_dim)

        # ── Decoders ────────────────────────────────────────────────────
        self.dec1 = VAEDecoder(latent_dim,   tabular_dim)
        self.dec2 = BiGRUDecoder(latent_dim, seq_len, seq_features)
        self.dec3 = RelationalDecoder(latent_dim, node_feat_dim)
        self.dec4 = SparseDecoder(latent_dim, ctx_dim)

        # ── Fusion ──────────────────────────────────────────────────────
        self.fusion = build_fusion(fusion_strategy, latent_dim, n_views=4)

        # ── Anomaly head ────────────────────────────────────────────────
        self.anomaly_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    # ═══════════════════════════════════════════════════════════════════════
    def forward(self, v1, v2, v3, v4):
        """
        Returns:
            zf          — fused latent (B, latent_dim)
            recons      — dict of reconstructed views
            latents     — dict of individual latents
            kl_loss     — VAE KL term
            sparse_loss — sparse-AE KL term
            gate_weights— fusion attention weights (for ablation)
            anomaly_logit
        """
        # ── encode ──────────────────────────────────────────────────────
        z1, mu, log_var = self.enc1(v1)
        z2              = self.enc2(v2)
        z3              = self.enc3(v3)
        z4, sparse_loss = self.enc4(v4)

        latents = {"z1": z1, "z2": z2, "z3": z3, "z4": z4}

        # ── fuse ────────────────────────────────────────────────────────
        zf, gate_weights = self.fusion([z1, z2, z3, z4])

        # ── decode ──────────────────────────────────────────────────────
        recons = {
            "v1": self.dec1(zf),
            "v2": self.dec2(zf),
            "v3": self.dec3(zf),
            "v4": self.dec4(zf),
        }

        # ── anomaly score ────────────────────────────────────────────────
        anomaly_logit = self.anomaly_head(zf).squeeze(-1)

        # ── KL loss ─────────────────────────────────────────────────────
        kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())

        return zf, recons, latents, kl_loss, sparse_loss, gate_weights, anomaly_logit

    # ═══════════════════════════════════════════════════════════════════════
    def compute_loss(self, v1, v2, v3, v4, labels,
                     class_weights=None, kl_beta_cur: float = 1.0):
        """Full composite loss."""
        zf, recons, latents, kl_loss, sparse_loss, gate_w, logit = \
            self.forward(v1, v2, v3, v4)

        # ── reconstruction losses ────────────────────────────────────────
        l_rec1 = F.mse_loss(recons["v1"], v1)
        l_rec2 = F.mse_loss(recons["v2"], v2)
        l_rec3 = F.mse_loss(recons["v3"], v3)
        l_rec4 = F.binary_cross_entropy_with_logits(recons["v4"], torch.sigmoid(v4))
        l_rec  = 0.4*l_rec1 + 0.3*l_rec2 + 0.15*l_rec3 + 0.15*l_rec4

        # ── cross-view consistency ───────────────────────────────────────
        pairs = [("z1","z2"),("z1","z3"),("z1","z4"),("z2","z3"),("z2","z4"),("z3","z4")]
        l_cons = sum(F.mse_loss(latents[a], latents[b]) for a,b in pairs) / len(pairs)

        # ── classification loss ──────────────────────────────────────────
        if class_weights is not None:
            pos_w = class_weights[1].to(logit.device)
        else:
            pos_w = torch.tensor(1.0)
        l_cls = F.binary_cross_entropy_with_logits(logit, labels, pos_weight=pos_w)

        # ── total ────────────────────────────────────────────────────────
        loss = (l_rec
                + self.lambda_cons   * l_cons
                + kl_beta_cur        * self.kl_beta * kl_loss
                + self.lambda_sparse * sparse_loss
                + l_cls)

        info = dict(
            loss=loss.item(), l_rec=l_rec.item(), l_cons=l_cons.item(),
            l_kl=kl_loss.item(), l_sparse=sparse_loss.item(), l_cls=l_cls.item(),
        )
        return loss, logit, info

    # ── convenience: anomaly score only (inference) ──────────────────────
    @torch.no_grad()
    def score(self, v1, v2, v3, v4) -> torch.Tensor:
        self.eval()
        _, _, _, _, _, _, logit = self.forward(v1, v2, v3, v4)
        return torch.sigmoid(logit)
