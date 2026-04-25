"""
models/encoders.py
All 4 encoder / decoder architectures + ViewProjector.

  E1 / D1 — VAE encoder/decoder        (tabular view)
  E2 / D2 — BiGRU + SDA encoder/decoder (temporal view)
  E3 / D3 — Relational encoder/decoder  (graph-node view)
  E4 / D4 — Sparse autoencoder          (contextual view)
  ViewProjector — maps any encoder output to latent_dim
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════
def _mlp(dims: list[int], activation=nn.ReLU, dropout: float = 0.2) -> nn.Sequential:
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i+1]))
        if i < len(dims) - 2:
            layers.append(nn.BatchNorm1d(dims[i+1]))
            layers.append(activation())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


# ═══════════════════════════════════════════════════════════════════════════
# View Projector — aligns encoder output dim → latent_dim
# ═══════════════════════════════════════════════════════════════════════════
class ViewProjector(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


# ═══════════════════════════════════════════════════════════════════════════
# E1 / D1  —  VAE Encoder / Decoder   (Tabular)
# ═══════════════════════════════════════════════════════════════════════════
class VAEEncoder(nn.Module):
    """Variational encoder: outputs (z, mu, log_var)."""

    def __init__(self, input_dim: int = 64, latent_dim: int = 128, hidden: int = 256):
        super().__init__()
        self.net     = _mlp([input_dim, hidden, hidden // 2])
        self.fc_mu   = nn.Linear(hidden // 2, latent_dim)
        self.fc_logv = nn.Linear(hidden // 2, latent_dim)

    def forward(self, x: torch.Tensor):
        h      = self.net(x)
        mu     = self.fc_mu(h)
        log_var= self.fc_logv(h).clamp(-10, 2)
        std    = torch.exp(0.5 * log_var)
        eps    = torch.randn_like(std)
        z      = mu + eps * std if self.training else mu
        return z, mu, log_var


class VAEDecoder(nn.Module):
    def __init__(self, latent_dim: int = 128, output_dim: int = 64, hidden: int = 256):
        super().__init__()
        self.net = _mlp([latent_dim, hidden // 2, hidden, output_dim])

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# ═══════════════════════════════════════════════════════════════════════════
# E2 / D2  —  BiGRU + Stacked Denoising Autoencoder  (Temporal)
# ═══════════════════════════════════════════════════════════════════════════
class BiGRUEncoder(nn.Module):
    """BiGRU encoder for sequential view (N, seq_len, seq_features)."""

    def __init__(self, seq_features: int = 8, latent_dim: int = 128,
                 hidden: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=seq_features, hidden_size=hidden,
            num_layers=num_layers, batch_first=True,
            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_w = nn.Linear(hidden * 2, 1)
        self.proj   = ViewProjector(hidden * 2, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, seq_features)
        out, _  = self.gru(x)                          # (B, T, 2H)
        attn    = torch.softmax(self.attn_w(out), dim=1)  # (B, T, 1)
        context = (attn * out).sum(dim=1)              # (B, 2H)
        return self.proj(context)


class BiGRUDecoder(nn.Module):
    def __init__(self, latent_dim: int = 128, seq_len: int = 10,
                 seq_features: int = 8, hidden: int = 128):
        super().__init__()
        self.seq_len     = seq_len
        self.seq_features= seq_features
        self.fc_init     = nn.Linear(latent_dim, hidden)
        self.gru         = nn.GRU(hidden, hidden, batch_first=True)
        self.out_proj    = nn.Linear(hidden, seq_features)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h0     = self.fc_init(z).unsqueeze(0)            # (1, B, H)
        inp    = h0.squeeze(0).unsqueeze(1).repeat(1, self.seq_len, 1)  # (B, T, H)
        out, _ = self.gru(inp, h0)                        # (B, T, H)
        return self.out_proj(out)                         # (B, T, seq_features)


# ═══════════════════════════════════════════════════════════════════════════
# E3 / D3  —  Relational / Graph Encoder / Decoder
# ═══════════════════════════════════════════════════════════════════════════
class RelationalEncoder(nn.Module):
    """Graph-node encoder using message-passing-like MLP layers."""

    def __init__(self, node_feat_dim: int = 32, latent_dim: int = 128,
                 hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.layer1  = nn.Linear(node_feat_dim, hidden)
        self.bn1     = nn.BatchNorm1d(hidden)
        self.layer2  = nn.Linear(hidden, hidden)
        self.bn2     = nn.BatchNorm1d(hidden)
        # Self-attention over feature dimension
        self.attn_q  = nn.Linear(hidden, hidden // 4)
        self.attn_k  = nn.Linear(hidden, hidden // 4)
        self.attn_v  = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.proj    = ViewProjector(hidden, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.bn1(self.layer1(x)), 0.2)
        h = F.leaky_relu(self.bn2(self.layer2(h)), 0.2)
        # self-attention (used as a feature interaction layer)
        q, k, v = self.attn_q(h), self.attn_k(h), self.attn_v(h)
        score   = torch.bmm(q.unsqueeze(2), k.unsqueeze(1)) / (q.shape[-1] ** 0.5)
        score   = torch.softmax(score.squeeze(-1), dim=-1)  # simple linear self-attn
        h       = h + self.dropout(v * score.unsqueeze(-1).mean(dim=1, keepdim=True))
        return self.proj(h)


class RelationalDecoder(nn.Module):
    def __init__(self, latent_dim: int = 128, output_dim: int = 32, hidden: int = 128):
        super().__init__()
        self.net = _mlp([latent_dim, hidden, output_dim])

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# ═══════════════════════════════════════════════════════════════════════════
# E4 / D4  —  Sparse Autoencoder   (Contextual)
# ═══════════════════════════════════════════════════════════════════════════
class SparseEncoder(nn.Module):
    """Sparse encoder with KL sparsity penalty on activations."""

    def __init__(self, input_dim: int = 32, latent_dim: int = 128,
                 hidden: int = 128, sparsity_target: float = 0.05):
        super().__init__()
        self.rho   = sparsity_target
        self.fc1   = nn.Linear(input_dim, hidden)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.fc2   = nn.Linear(hidden, latent_dim)
        self.proj  = ViewProjector(latent_dim, latent_dim)

    def forward(self, x: torch.Tensor):
        h    = torch.sigmoid(self.bn1(self.fc1(x)))      # sigmoid → sparsity
        z    = self.fc2(h)
        z    = self.proj(z)
        # sparsity loss: KL(rho || rho_hat)
        rho_hat = h.mean(dim=0).clamp(1e-6, 1 - 1e-6)
        rho     = torch.full_like(rho_hat, self.rho)
        kl_loss = (rho * torch.log(rho / rho_hat) +
                   (1 - rho) * torch.log((1 - rho) / (1 - rho_hat))).mean()
        return z, kl_loss


class SparseDecoder(nn.Module):
    def __init__(self, latent_dim: int = 128, output_dim: int = 32, hidden: int = 128):
        super().__init__()
        self.net = _mlp([latent_dim, hidden, output_dim])

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)
