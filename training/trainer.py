"""
training/trainer.py
Training loop with:
  - KL annealing (warmup β schedule)
  - Early stopping
  - WandB logging (optional)
  - Checkpoint saving
  - Progressive multi-dataset training
"""

import os
import time
import numpy as np
import torch
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════════
def _kl_beta_schedule(epoch: int, warmup_epochs: int) -> float:
    """Linear warm-up of KL weight from 0 → 1."""
    return min(1.0, epoch / max(warmup_epochs, 1))


# ═══════════════════════════════════════════════════════════════════════════
def train(
    model,
    train_loader,
    val_loader,
    class_weights    = None,
    n_epochs:   int  = 50,
    lr:       float  = 1e-3,
    weight_decay: float = 1e-5,
    warmup_epochs: int  = 10,
    patience:   int  = 15,
    device           = None,
    run_name:   str  = "mvae_run",
    save_dir:   str  = "outputs",
    use_wandb:  bool = False,
) -> dict:
    """
    Train MultiViewAutoencoder.
    Returns history dict with train/val loss curves.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(save_dir, exist_ok=True)
    model = model.to(device)
    if class_weights is not None:
        class_weights = class_weights.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=lr/20)

    if use_wandb and WANDB_AVAILABLE:
        wandb.init(project="financial-mvae", name=run_name, reinit=True)

    history     = {"train_loss": [], "val_loss": [], "val_auc": []}
    best_val    = float("inf")
    patience_ct = 0
    best_path   = os.path.join(save_dir, f"{run_name}_best.pt")

    print(f"\n  Training: {run_name}  |  {n_epochs} epochs  |  device={device}")
    print("  " + "─"*55)

    for epoch in range(1, n_epochs + 1):
        kl_beta_cur = _kl_beta_schedule(epoch, warmup_epochs)
        t0          = time.time()

        # ── train ────────────────────────────────────────────────────────
        model.train()
        tr_losses = []
        for batch in train_loader:
            v1, v2, v3, v4, labels = [b.to(device) for b in batch]
            optimizer.zero_grad()
            loss, _, _ = model.compute_loss(
                v1, v2, v3, v4, labels,
                class_weights=class_weights,
                kl_beta_cur=kl_beta_cur,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_losses.append(loss.item())

        # ── validate ─────────────────────────────────────────────────────
        val_loss, val_auc = _validate(model, val_loader, class_weights,
                                       kl_beta_cur, device)
        scheduler.step()

        tr_mean = np.mean(tr_losses)
        history["train_loss"].append(tr_mean)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        elapsed = time.time() - t0
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:>3}/{n_epochs} | "
                  f"train={tr_mean:.4f}  val={val_loss:.4f}  "
                  f"auc={val_auc:.4f}  β={kl_beta_cur:.2f}  "
                  f"[{elapsed:.1f}s]")

        if use_wandb and WANDB_AVAILABLE:
            wandb.log({"train_loss": tr_mean, "val_loss": val_loss,
                       "val_auc": val_auc, "kl_beta": kl_beta_cur}, step=epoch)

        # ── early stopping + checkpoint ──────────────────────────────────
        if val_loss < best_val - 1e-4:
            best_val    = val_loss
            patience_ct = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_ct += 1
            if patience_ct >= patience:
                print(f"  Early stopping at epoch {epoch}.")
                break

    print(f"  Best val loss: {best_val:.4f}  (saved → {best_path})")
    _plot_training_curves(history, run_name, save_dir)

    if use_wandb and WANDB_AVAILABLE:
        wandb.finish()

    return history


# ═══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def _validate(model, loader, class_weights, kl_beta_cur, device):
    from sklearn.metrics import roc_auc_score
    model.eval()
    losses, all_logits, all_labels = [], [], []
    for batch in loader:
        v1, v2, v3, v4, labels = [b.to(device) for b in batch]
        loss, logit, _ = model.compute_loss(
            v1, v2, v3, v4, labels,
            class_weights=class_weights,
            kl_beta_cur=kl_beta_cur,
        )
        losses.append(loss.item())
        all_logits.append(torch.sigmoid(logit).cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_logits = np.concatenate(all_logits)
    all_labels = np.concatenate(all_labels)
    try:
        auc = roc_auc_score(all_labels, all_logits)
    except Exception:
        auc = 0.5
    return np.mean(losses), auc


# ═══════════════════════════════════════════════════════════════════════════
def _plot_training_curves(history: dict, run_name: str, save_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"], label="Train", color="#2196F3")
    axes[0].plot(history["val_loss"],   label="Val",   color="#F44336")
    axes[0].set_title("Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(history["val_auc"], color="#4CAF50", label="Val AUC-ROC")
    axes[1].axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_title("Validation AUC-ROC", fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("AUC")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    axes[1].set_ylim(0.4, 1.05)

    plt.suptitle(f"Training — {run_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(save_dir, f"training_curves_{run_name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Training curves saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════
# Progressive multi-dataset training
# ═══════════════════════════════════════════════════════════════════════════
def progressive_train(model, dataset_loaders: list[dict],
                      device=None, save_dir: str = "outputs") -> list[dict]:
    """
    Train sequentially across multiple datasets (curriculum learning).

    Each element of dataset_loaders is a dict with keys:
        name, train_loader, val_loader, class_weights,
        n_epochs, lr, freeze_lower_layers (bool)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    histories = []
    for phase, cfg in enumerate(dataset_loaders, 1):
        print(f"\n  ▶ Phase {phase}/{len(dataset_loaders)}: {cfg['name']}")

        if cfg.get("freeze_lower_layers", False):
            _freeze_lower_layers(model)
        else:
            _unfreeze_all(model)

        hist = train(
            model,
            train_loader  = cfg["train_loader"],
            val_loader    = cfg["val_loader"],
            class_weights = cfg.get("class_weights"),
            n_epochs      = cfg.get("n_epochs", 10),
            lr            = cfg.get("lr", 1e-3),
            device        = device,
            run_name      = f"progressive_phase{phase}_{cfg['name']}",
            save_dir      = save_dir,
        )
        histories.append(hist)

    _unfreeze_all(model)
    return histories


def _freeze_lower_layers(model) -> None:
    for name, param in model.named_parameters():
        if any(k in name for k in ["enc1", "enc2", "enc3", "enc4",
                                    "dec1", "dec2", "dec3", "dec4"]):
            param.requires_grad = False
    print("  [freeze] Encoder/decoder layers frozen.")


def _unfreeze_all(model) -> None:
    for param in model.parameters():
        param.requires_grad = True
