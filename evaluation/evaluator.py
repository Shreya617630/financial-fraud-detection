"""
evaluation/evaluator.py
Full evaluation suite:
  - Evaluator       : AUC-ROC, AUC-PR, EER, F1, Fisher FDR, confusion matrix
  - AblationTester  : gate weight shift under view corruption
  - LatentVisualiser: t-SNE / UMAP plots
  - compare_fusion_strategies: bar chart comparison
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    confusion_matrix, f1_score,
)
from sklearn.preprocessing import label_binarize


# ═══════════════════════════════════════════════════════════════════════════
class Evaluator:
    def __init__(self, model, device, save_dir: str = "outputs/eval"):
        self.model    = model
        self.device   = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    # ── data collection ─────────────────────────────────────────────────
    @torch.no_grad()
    def collect(self, loader) -> dict:
        self.model.eval()
        scores, labels, latents, gate_ws = [], [], [], []

        for batch in loader:
            v1, v2, v3, v4, y = [b.to(self.device) for b in batch]
            zf, recons, zs, _, _, gw, logit = self.model(v1, v2, v3, v4)

            scores.append(torch.sigmoid(logit).cpu().numpy())
            labels.append(y.cpu().numpy())
            latents.append(zf.cpu().numpy())
            gate_ws.append(gw.cpu().numpy())

        return {
            "scores":   np.concatenate(scores),
            "labels":   np.concatenate(labels),
            "latents":  np.concatenate(latents),
            "gate_w":   np.concatenate(gate_ws),
        }

    # ── metric computation ───────────────────────────────────────────────
    def compute_metrics(self, results: dict) -> dict:
        scores = results["scores"]
        labels = results["labels"].astype(int)

        auc_roc = roc_auc_score(labels, scores)
        auc_pr  = average_precision_score(labels, scores)

        # EER
        fpr, tpr, thr = roc_curve(labels, scores)
        fnr    = 1 - tpr
        eer_idx = np.argmin(np.abs(fnr - fpr))
        eer     = (fpr[eer_idx] + fnr[eer_idx]) / 2

        # F1 at optimal threshold
        prec, rec, pr_thr = precision_recall_curve(labels, scores)
        f1s     = 2 * prec * rec / (prec + rec + 1e-8)
        best_t  = pr_thr[np.argmax(f1s[:-1])] if len(pr_thr) > 0 else 0.5
        preds   = (scores >= best_t).astype(int)
        f1      = f1_score(labels, preds, zero_division=0)

        # Fisher Discriminant Ratio
        fdr = self._fisher_fdr(results["latents"], labels)

        # confusion matrix
        cm = confusion_matrix(labels, preds)

        metrics = dict(
            auc_roc=auc_roc, auc_pr=auc_pr, eer=eer,
            f1=f1, fdr=fdr, best_threshold=best_t,
            confusion_matrix=cm,
        )

        print(f"\n  AUC-ROC  : {auc_roc:.4f}")
        print(f"  AUC-PR   : {auc_pr:.4f}")
        print(f"  EER      : {eer:.4f}")
        print(f"  F1@Opt   : {f1:.4f}  (threshold={best_t:.3f})")
        print(f"  Fisher FDR: {fdr:.4f}")
        return metrics

    # ── plots ────────────────────────────────────────────────────────────
    def plot_roc_pr(self, results: dict, run_name: str = "run") -> None:
        scores = results["scores"]
        labels = results["labels"].astype(int)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # ROC
        fpr, tpr, _ = roc_curve(labels, scores)
        auc = roc_auc_score(labels, scores)
        axes[0].plot(fpr, tpr, color="#2196F3", lw=2, label=f"AUC={auc:.4f}")
        axes[0].plot([0,1],[0,1],"k--", alpha=0.5)
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate")
        axes[0].set_title("ROC Curve", fontweight="bold")
        axes[0].legend(); axes[0].grid(alpha=0.3)

        # PR
        prec, rec, _ = precision_recall_curve(labels, scores)
        ap = average_precision_score(labels, scores)
        axes[1].plot(rec, prec, color="#F44336", lw=2, label=f"AP={ap:.4f}")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].set_title("Precision-Recall Curve", fontweight="bold")
        axes[1].legend(); axes[1].grid(alpha=0.3)

        plt.suptitle(f"Evaluation — {run_name}", fontsize=12, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(self.save_dir, f"roc_pr_{run_name}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  ROC/PR curves saved → {path}")

    def plot_confusion_matrix(self, cm: np.ndarray, run_name: str = "run") -> None:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Legit","Fraud"], yticklabels=["Legit","Fraud"],
                    ax=ax, cbar=False)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {run_name}", fontweight="bold")
        plt.tight_layout()
        path = os.path.join(self.save_dir, f"confusion_matrix_{run_name}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()

    # ── Fisher FDR ───────────────────────────────────────────────────────
    @staticmethod
    def _fisher_fdr(latents: np.ndarray, labels: np.ndarray) -> float:
        fraud = latents[labels == 1]
        legit = latents[labels == 0]
        if len(fraud) == 0 or len(legit) == 0:
            return 0.0
        mu_f  = fraud.mean(axis=0)
        mu_l  = legit.mean(axis=0)
        var_f = fraud.var(axis=0) + 1e-8
        var_l = legit.var(axis=0) + 1e-8
        fdr   = np.sum((mu_f - mu_l)**2) / (np.sum(var_f) + np.sum(var_l))
        return float(fdr)


# ═══════════════════════════════════════════════════════════════════════════
class AblationTester:
    """Test fusion gate robustness under view corruption."""

    CORRUPTIONS = {
        "gaussian": lambda x, rng: x + torch.tensor(rng.normal(0, 2, x.shape), dtype=x.dtype, device=x.device),
        "zero":     lambda x, rng: torch.zeros_like(x),
        "mask50":   lambda x, rng: x * torch.tensor((rng.random(x.shape) > 0.5).astype(np.float32), device=x.device),
    }

    def __init__(self, model, device, save_dir: str = "outputs/ablation"):
        self.model    = model
        self.device   = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    @torch.no_grad()
    def run(self, loader, corruption: str = "gaussian",
            n_batches: int = 50) -> dict[str, np.ndarray]:
        corrupt_fn = self.CORRUPTIONS.get(corruption, self.CORRUPTIONS["gaussian"])
        rng        = np.random.default_rng(0)
        self.model.eval()

        # baseline gate weights (no corruption)
        base_weights = {i: [] for i in range(4)}
        corr_weights = {i: {j: [] for j in range(4)} for i in range(4)}

        for bi, batch in enumerate(loader):
            if bi >= n_batches:
                break
            v1, v2, v3, v4, _ = [b.to(self.device) for b in batch]
            views = [v1, v2, v3, v4]

            # baseline
            _, _, _, _, _, gw, _ = self.model(*views)
            for j in range(4):
                base_weights[j].append(gw[:, j].mean().item())

            # corrupt each view in turn
            for i in range(4):
                views_c = views.copy()
                views_c[i] = corrupt_fn(views[i], rng)
                _, _, _, _, _, gw_c, _ = self.model(*views_c)
                for j in range(4):
                    corr_weights[i][j].append(gw_c[:, j].mean().item())

        base_mean = {j: np.mean(base_weights[j]) for j in range(4)}
        corr_mean = {i: {j: np.mean(corr_weights[i][j]) for j in range(4)} for i in range(4)}

        self._plot(base_mean, corr_mean, corruption)

        print(f"\n  Ablation ({corruption}) — gate weight shift:")
        print(f"  {'View':<6} {'Base':>8} ", end="")
        for i in range(4): print(f"{'Corrupt'+str(i+1):>12}", end="")
        print()
        for j in range(4):
            print(f"  w{j+1:<5} {base_mean[j]:>8.4f} ", end="")
            for i in range(4):
                print(f"{corr_mean[i][j]:>12.4f}", end="")
            print()

        return {"base": base_mean, "corrupted": corr_mean}

    def _plot(self, base: dict, corr: dict, corruption: str) -> None:
        n      = 4
        labels = [f"w{i+1}" for i in range(n)]
        x      = np.arange(n)
        width  = 0.15
        colors = ["#2196F3","#F44336","#4CAF50","#FF9800","#9C27B0"]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - 2*width, [base[j] for j in range(n)], width,
               label="Baseline", color=colors[0], alpha=0.9)
        for i in range(n):
            ax.bar(x + (i-1)*width, [corr[i][j] for j in range(n)], width,
                   label=f"V{i+1} corrupt", color=colors[i+1], alpha=0.75)

        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylabel("Mean Gate Weight")
        ax.set_title(f"Ablation: Gate Weights Under '{corruption}' Corruption",
                     fontweight="bold")
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        path = os.path.join(self.save_dir, f"ablation_weights_{corruption}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()


# ═══════════════════════════════════════════════════════════════════════════
class LatentVisualiser:
    def __init__(self, save_dir: str = "outputs/latent_viz"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def plot(self, results: dict, run_name: str = "run",
             method: str = "tsne", n_samples: int = 2000) -> None:
        latents = results["latents"]
        labels  = results["labels"].astype(int)

        # subsample
        if len(latents) > n_samples:
            idx     = np.random.choice(len(latents), n_samples, replace=False)
            latents = latents[idx]
            labels  = labels[idx]

        emb = self._embed(latents, method)

        fig, ax = plt.subplots(figsize=(8, 7))
        scatter = ax.scatter(emb[:, 0], emb[:, 1],
                             c=labels, cmap="RdBu_r",
                             alpha=0.6, s=8, edgecolors="none")
        plt.colorbar(scatter, ax=ax, label="Label (1=Fraud)")
        ax.set_title(f"Latent Space ({method.upper()}) — {run_name}",
                     fontweight="bold")
        ax.set_xlabel(f"{method.upper()}-1"); ax.set_ylabel(f"{method.upper()}-2")
        plt.tight_layout()
        path = os.path.join(self.save_dir, f"{method}_{run_name}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  {method.upper()} saved → {path}")

    def _embed(self, X: np.ndarray, method: str) -> np.ndarray:
        if method == "tsne":
            from sklearn.manifold import TSNE
            return TSNE(n_components=2, random_state=42,
                        perplexity=30, n_iter=300).fit_transform(X)
        elif method == "umap":
            import umap
            return umap.UMAP(n_components=2, random_state=42).fit_transform(X)
        else:
            raise ValueError(f"Unknown method: {method}")


# ═══════════════════════════════════════════════════════════════════════════
def compare_fusion_strategies(strategy_results: dict, save_dir: str = "outputs") -> None:
    os.makedirs(save_dir, exist_ok=True)
    names   = list(strategy_results.keys())
    metrics = ["auc_roc", "auc_pr", "f1"]
    colors  = ["#2196F3", "#4CAF50", "#F44336"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, metric, color in zip(axes, metrics, colors):
        vals = [strategy_results[n].get(metric, 0) for n in names]
        bars = ax.bar(names, vals, color=color, alpha=0.8, edgecolor="white")
        ax.set_title(metric.upper().replace("_", "-"), fontweight="bold")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.01,
                    f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")

    plt.suptitle("Fusion Strategy Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(save_dir, "fusion_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Fusion comparison saved → {path}")
