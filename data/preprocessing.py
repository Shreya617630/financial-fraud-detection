"""
data/preprocessing.py
Preprocesses a raw DataFrame into 4 views and returns DataLoaders.

Views:
  V1 — Tabular   : scaled numeric features (PCA to tabular_size)
  V2 — Temporal  : synthetic time-sequence (seq_len × seq_features)
  V3 — Graph     : relational/graph-node features (node_feat_dim)
  V4 — Contextual: context/category embedding (contextual_size)
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")


class Preprocessor:
    def __init__(
        self,
        label_col:          str   = "isFraud",
        tabular_size:       int   = 64,
        seq_len:            int   = 10,
        seq_features:       int   = 8,
        node_feat_dim:      int   = 32,
        contextual_size:    int   = 32,
        batch_size:         int   = 256,
        val_size:           float = 0.15,
        test_size:          float = 0.15,
        random_state:       int   = 42,
        imbalance_strategy: str   = "weights",   # "weights" | "oversample" | "none"
    ):
        self.label_col           = label_col
        self.tabular_size        = tabular_size
        self.seq_len             = seq_len
        self.seq_features        = seq_features
        self.node_feat_dim       = node_feat_dim
        self.contextual_size     = contextual_size
        self.batch_size          = batch_size
        self.val_size            = val_size
        self.test_size           = test_size
        self.random_state        = random_state
        self.imbalance_strategy  = imbalance_strategy

        # fitted objects (saved for cross-dataset inference)
        self.imputer    = SimpleImputer(strategy="median")
        self.scaler     = RobustScaler()
        self.pca        = None
        self.pca_seq    = None
        self.fitted     = False

    # ═══════════════════════════════════════════════════════════════════════
    def run(self, df: pd.DataFrame):
        """Full preprocessing pipeline. Returns (train_loader, val_loader,
        test_loader, class_weights, views_dict)."""
        labels = df[self.label_col].values.astype(np.float32)
        X_num  = self._extract_numeric(df)

        # ── fit / transform ─────────────────────────────────────────────
        if not self.fitted:
            X_num = self.imputer.fit_transform(X_num)
            X_num = self.scaler.fit_transform(X_num)
            self.fitted = True
        else:
            X_num = self.imputer.transform(X_num)
            X_num = self.scaler.transform(X_num)

        # ── build 4 views ───────────────────────────────────────────────
        v1 = self._build_tabular(X_num)
        v2 = self._build_temporal(X_num)
        v3 = self._build_graph(X_num)
        v4 = self._build_contextual(X_num, df)

        views = {
            "view1_tab":   v1,
            "view2_seq":   v2,
            "view3_graph": v3,
            "view4_ctx":   v4,
        }

        # ── split ────────────────────────────────────────────────────────
        idx = np.arange(len(labels))
        idx_tr, idx_tmp, y_tr, y_tmp = train_test_split(
            idx, labels, test_size=self.val_size + self.test_size,
            stratify=labels, random_state=self.random_state
        )
        relative_test = self.test_size / (self.val_size + self.test_size)
        idx_val, idx_te, y_val, y_te = train_test_split(
            idx_tmp, y_tmp, test_size=relative_test,
            stratify=y_tmp, random_state=self.random_state
        )

        # ── class weights ────────────────────────────────────────────────
        n_neg = (y_tr == 0).sum()
        n_pos = (y_tr == 1).sum()
        class_weights = torch.tensor(
            [1.0, n_neg / max(n_pos, 1)], dtype=torch.float32
        )

        # ── DataLoaders ──────────────────────────────────────────────────
        def _loader(idx_split, shuffle, oversample=False):
            ds = TensorDataset(
                torch.from_numpy(v1[idx_split]),
                torch.from_numpy(v2[idx_split]),
                torch.from_numpy(v3[idx_split]),
                torch.from_numpy(v4[idx_split]),
                torch.from_numpy(labels[idx_split]),
            )
            if oversample and self.imbalance_strategy == "oversample":
                y_s    = labels[idx_split]
                w      = np.where(y_s == 1, n_neg / max(n_pos, 1), 1.0)
                sampler = WeightedRandomSampler(w, len(w), replacement=True)
                return DataLoader(ds, batch_size=self.batch_size,
                                  sampler=sampler, num_workers=0, pin_memory=False)
            return DataLoader(ds, batch_size=self.batch_size,
                              shuffle=shuffle, num_workers=0, pin_memory=False)

        train_loader = _loader(idx_tr,  shuffle=True,  oversample=True)
        val_loader   = _loader(idx_val, shuffle=False)
        test_loader  = _loader(idx_te,  shuffle=False)

        print(f"  Train: {len(idx_tr):,}  |  Val: {len(idx_val):,}  |  Test: {len(idx_te):,}")
        print(f"  Class weight (fraud): {class_weights[1]:.2f}×")
        return train_loader, val_loader, test_loader, class_weights, views

    # ═══════════════════════════════════════════════════════════════════════
    # View builders
    # ═══════════════════════════════════════════════════════════════════════
    def _build_tabular(self, X: np.ndarray) -> np.ndarray:
        """V1: reduce to tabular_size via PCA."""
        n_components = min(self.tabular_size, X.shape[1], X.shape[0])
        if self.pca is None:
            self.pca = PCA(n_components=n_components, random_state=self.random_state)
            out = self.pca.fit_transform(X)
        else:
            out = self.pca.transform(X)
        # pad if needed
        if out.shape[1] < self.tabular_size:
            pad = np.zeros((out.shape[0], self.tabular_size - out.shape[1]), dtype=np.float32)
            out = np.concatenate([out, pad], axis=1)
        return out[:, :self.tabular_size].astype(np.float32)

    def _build_temporal(self, X: np.ndarray) -> np.ndarray:
        """V2: rolling-window view → (N, seq_len, seq_features)."""
        n_components = min(self.seq_features, X.shape[1])
        if self.pca_seq is None:
            self.pca_seq = PCA(n_components=n_components, random_state=self.random_state)
            seq_base = self.pca_seq.fit_transform(X)
        else:
            seq_base = self.pca_seq.transform(X)

        if seq_base.shape[1] < self.seq_features:
            pad = np.zeros((seq_base.shape[0], self.seq_features - seq_base.shape[1]),
                           dtype=np.float32)
            seq_base = np.concatenate([seq_base, pad], axis=1)
        seq_base = seq_base[:, :self.seq_features]

        # simulate seq_len time steps with small Gaussian jitter
        rng  = np.random.default_rng(self.random_state)
        seqs = np.stack(
            [seq_base + rng.normal(0, 0.01, seq_base.shape) for _ in range(self.seq_len)],
            axis=1
        )
        return seqs.astype(np.float32)   # (N, seq_len, seq_features)

    def _build_graph(self, X: np.ndarray) -> np.ndarray:
        """V3: graph-node features via random projection."""
        rng = np.random.default_rng(self.random_state + 1)
        W   = rng.standard_normal((X.shape[1], self.node_feat_dim)).astype(np.float32)
        W  /= np.linalg.norm(W, axis=0, keepdims=True) + 1e-8
        out = X @ W
        out = np.tanh(out)
        return out.astype(np.float32)

    def _build_contextual(self, X: np.ndarray, df: pd.DataFrame) -> np.ndarray:
        """V4: contextual / categorical view (encode cats + top numeric)."""
        rng       = np.random.default_rng(self.random_state + 2)
        cat_cols  = df.select_dtypes(include=["object", "category"]).columns.tolist()
        cat_cols  = [c for c in cat_cols if c != self.label_col]

        parts = []
        for col in cat_cols[:4]:
            enc = pd.Categorical(df[col]).codes.astype(np.float32)
            enc = (enc - enc.mean()) / (enc.std() + 1e-8)
            parts.append(enc.reshape(-1, 1))

        n_remaining = self.contextual_size - len(parts)
        if n_remaining > 0:
            W   = rng.standard_normal((X.shape[1], n_remaining)).astype(np.float32)
            W  /= np.linalg.norm(W, axis=0, keepdims=True) + 1e-8
            parts.append((X @ W).astype(np.float32))

        ctx = np.concatenate(parts, axis=1) if parts else X[:, :self.contextual_size]
        ctx = ctx[:, :self.contextual_size]
        if ctx.shape[1] < self.contextual_size:
            pad = np.zeros((ctx.shape[0], self.contextual_size - ctx.shape[1]), dtype=np.float32)
            ctx = np.concatenate([ctx, pad], axis=1)
        return ctx.astype(np.float32)

    def _extract_numeric(self, df: pd.DataFrame) -> np.ndarray:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        num_cols = [c for c in num_cols if c != self.label_col]
        return df[num_cols].values.astype(np.float32)
