"""
╔══════════════════════════════════════════════════════════════════╗
║   MULTI-VIEW AUTOENCODER — FINANCIAL ANOMALY DETECTION          ║
║   Main Colab Notebook  (run cell by cell)                       ║
║                                                                  ║
║   Complete Pipeline:                                             ║
║     1. Install & Imports                                         ║
║     2. Load & Analyse Datasets                                   ║
║     3. Preprocess → 4 Views                                      ║
║     4. Build Multi-View AE Model                                 ║
║     5. Train (with WandB logging)                                ║
║     6. Evaluate All Fusion Strategies                            ║
║     7. Ablation Test (corruption robustness)                     ║
║     8. Latent Space Visualisation (t-SNE / UMAP)                 ║
║     9. Cross-Dataset Generalisation                              ║
╚══════════════════════════════════════════════════════════════════╝
"""

# ═══════════════════════════════════════════════════════════════
# CELL 1: INSTALL DEPENDENCIES
# ═══════════════════════════════════════════════════════════════
"""
Run this cell FIRST in Colab:

!pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
!pip install torch-geometric
!pip install umap-learn imbalanced-learn wandb tqdm seaborn plotly
!pip install scikit-learn pandas numpy matplotlib scipy networkx
"""

# ═══════════════════════════════════════════════════════════════
# CELL 2: MOUNT DRIVE & SET PROJECT ROOT
# ═══════════════════════════════════════════════════════════════
"""
from google.colab import drive
drive.mount('/content/drive')

import sys, os
PROJECT_ROOT = '/content/drive/MyDrive/financial_mvae'
os.makedirs(PROJECT_ROOT, exist_ok=True)
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)
"""

# ═══════════════════════════════════════════════════════════════
# CELL 3: IMPORTS
# ═══════════════════════════════════════════════════════════════
import os, sys, warnings
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

# project modules (ensure CWD = financial_mvae/)
sys.path.insert(0, os.path.abspath('.'))
from data.data_loader    import DatasetLoader, EDAAnalyzer, print_dataset_summary
from data.preprocessing  import Preprocessor
from models.encoders     import (VAEEncoder, VAEDecoder, BiGRUEncoder, BiGRUDecoder,
                                  RelationalEncoder, RelationalDecoder,
                                  SparseEncoder, SparseDecoder, ViewProjector)
from models.mvae_system  import MultiViewAutoencoder
from fusion.meta_fusion  import build_fusion, FUSION_REGISTRY
from training.trainer    import train, progressive_train
from evaluation.evaluator import (Evaluator, AblationTester,
                                   LatentVisualiser, compare_fusion_strategies)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")


# ═══════════════════════════════════════════════════════════════
# CELL 4: CONFIGURATION
# ═══════════════════════════════════════════════════════════════
CFG = {
    # View dimensions
    "tabular_dim":      64,
    "seq_len":          10,
    "seq_features":     8,
    "node_feat_dim":    32,
    "ctx_dim":          32,
    "latent_dim":       128,

    # Training
    "batch_size":       256,
    "n_epochs":         50,       # reduce to 10 for quick test
    "lr":               1e-3,
    "weight_decay":     1e-5,
    "warmup_epochs":    10,
    "patience":         15,

    # Loss weights
    "kl_beta":          1.0,
    "lambda_cons":      0.1,
    "lambda_sparse":    0.01,

    # Fusion strategy for main model
    "fusion_strategy":  "combined",   # RECOMMENDED

    # Dataset — change to the one you want to train on first
    "primary_dataset":  "ulb_cc",     # smallest → fastest for testing

    # Output
    "save_dir":         "outputs",
    "use_wandb":        False,        # set True when wandb account is configured
}

os.makedirs(CFG["save_dir"], exist_ok=True)
print("Configuration loaded ✓")


# ═══════════════════════════════════════════════════════════════
# CELL 5: LOAD DATASETS & EDA
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 1: DATA LOADING & DOMAIN ANALYSIS")
print("="*60)

# ── Upload your CSV files to Colab via Files panel (left sidebar)
# ── or adjust paths to your Google Drive paths:
#
#   DATASET_PATHS["ieee_cis"] = "/content/drive/MyDrive/data/train_transaction.csv"
#   DATASET_PATHS["paysim"]   = "/content/drive/MyDrive/data/paysim.csv"
#   DATASET_PATHS["ulb_cc"]   = "/content/drive/MyDrive/data/creditcard.csv"
#   DATASET_PATHS["elliptic"] = "/content/drive/MyDrive/data/elliptic_txs_features.csv"

loader   = DatasetLoader(sample_size=50_000)
datasets = loader.load_all()
print_dataset_summary(datasets)

# ── Run EDA
eda = EDAAnalyzer(datasets, save_dir=f"{CFG['save_dir']}/eda")
eda.run_all()


# ═══════════════════════════════════════════════════════════════
# CELL 6: PREPROCESS PRIMARY DATASET → 4 VIEWS
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 2: PREPROCESSING → MULTI-VIEW CONSTRUCTION")
print("="*60)

# Select dataset and its label column
DATASET_NAME = CFG["primary_dataset"]   # change to "ieee_cis", "paysim", "elliptic"
LABEL_MAP = {
    "ieee_cis": "isFraud",
    "paysim":   "isFraud",
    "ulb_cc":   "Class",
    "elliptic": "isFraud",
}
label_col = LABEL_MAP[DATASET_NAME]

preprocessor = Preprocessor(
    label_col         = label_col,
    tabular_size      = CFG["tabular_dim"],
    seq_len           = CFG["seq_len"],
    seq_features      = CFG["seq_features"],
    node_feat_dim     = CFG["node_feat_dim"],
    contextual_size   = CFG["ctx_dim"],
    batch_size        = CFG["batch_size"],
    imbalance_strategy= "weights",
)

train_loader, val_loader, test_loader, class_weights, views = \
    preprocessor.run(datasets[DATASET_NAME])

print(f"\n  Dataset       : {DATASET_NAME}")
print(f"  View 1 shape  : {views['view1_tab'].shape}")
print(f"  View 2 shape  : {views['view2_seq'].shape}")
print(f"  View 3 shape  : {views['view3_graph'].shape}")
print(f"  View 4 shape  : {views['view4_ctx'].shape}")
print(f"  Class weights : {class_weights.numpy()}")


# ═══════════════════════════════════════════════════════════════
# CELL 7: BUILD MODEL
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 3: BUILD MULTI-VIEW AUTOENCODER")
print("="*60)

model = MultiViewAutoencoder(
    tabular_dim      = CFG["tabular_dim"],
    seq_len          = CFG["seq_len"],
    seq_features     = CFG["seq_features"],
    node_feat_dim    = CFG["node_feat_dim"],
    ctx_dim          = CFG["ctx_dim"],
    latent_dim       = CFG["latent_dim"],
    fusion_strategy  = CFG["fusion_strategy"],
    kl_beta          = CFG["kl_beta"],
    lambda_cons      = CFG["lambda_cons"],
    lambda_sparse    = CFG["lambda_sparse"],
)

# Count parameters
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n  Fusion strategy : {CFG['fusion_strategy']}")
print(f"  Latent dim      : {CFG['latent_dim']}")
print(f"  Total params    : {total_params:,}")

# Print model architecture summary
print("\n  Encoder Architecture:")
print(f"    E1 (VAE/Tabular)    : {CFG['tabular_dim']} → {CFG['latent_dim']}")
print(f"    E2 (BiGRU/Temporal) : ({CFG['seq_len']}×{CFG['seq_features']}) → {CFG['latent_dim']}")
print(f"    E3 (Graph/Relational): {CFG['node_feat_dim']} → {CFG['latent_dim']}")
print(f"    E4 (Sparse/Contextual): {CFG['ctx_dim']} → {CFG['latent_dim']}")
print(f"  Fusion: {CFG['fusion_strategy']} → zf ∈ R^{CFG['latent_dim']}")


# ═══════════════════════════════════════════════════════════════
# CELL 8: TRAIN MODEL
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 4: TRAINING")
print("="*60)

# ── Optional: configure WandB ──────────────────────────────────
# import wandb
# wandb.login()   # enter API key from wandb.ai/settings

history = train(
    model          = model,
    train_loader   = train_loader,
    val_loader     = val_loader,
    class_weights  = class_weights,
    n_epochs       = CFG["n_epochs"],
    lr             = CFG["lr"],
    weight_decay   = CFG["weight_decay"],
    warmup_epochs  = CFG["warmup_epochs"],
    patience       = CFG["patience"],
    device         = DEVICE,
    run_name       = f"{CFG['fusion_strategy']}_{DATASET_NAME}",
    save_dir       = CFG["save_dir"],
    use_wandb      = CFG["use_wandb"],
)


# ═══════════════════════════════════════════════════════════════
# CELL 9: EVALUATE ON TEST SET
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 5: EVALUATION")
print("="*60)

# Load best saved weights
best_path = f"{CFG['save_dir']}/{CFG['fusion_strategy']}_{DATASET_NAME}_best.pt"
if os.path.exists(best_path):
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    print(f"  Loaded best model from: {best_path}")

evaluator = Evaluator(model, DEVICE, save_dir=f"{CFG['save_dir']}/eval")

# Collect results
test_results = evaluator.collect(test_loader)
metrics      = evaluator.compute_metrics(test_results)

# Plots
evaluator.plot_roc_pr(test_results, run_name=f"{CFG['fusion_strategy']}_{DATASET_NAME}")
evaluator.plot_confusion_matrix(metrics["confusion_matrix"],
                                 run_name=f"{CFG['fusion_strategy']}_{DATASET_NAME}")


# ═══════════════════════════════════════════════════════════════
# CELL 10: COMPARE ALL FUSION STRATEGIES
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 6: FUSION STRATEGY COMPARISON")
print("="*60)

strategy_results = {}

for strategy in FUSION_REGISTRY.keys():
    print(f"\n  Training strategy: {strategy} …")
    # build fresh model with this fusion strategy
    m_strat = MultiViewAutoencoder(
        tabular_dim=CFG["tabular_dim"], seq_len=CFG["seq_len"],
        seq_features=CFG["seq_features"], node_feat_dim=CFG["node_feat_dim"],
        ctx_dim=CFG["ctx_dim"], latent_dim=CFG["latent_dim"],
        fusion_strategy=strategy,
    )
    # quick training (5 epochs for comparison)
    train(m_strat, train_loader, val_loader, class_weights=class_weights,
          n_epochs=5, lr=CFG["lr"], run_name=f"compare_{strategy}",
          save_dir=f"{CFG['save_dir']}/compare", use_wandb=False,
          patience=5, device=DEVICE)

    ev   = Evaluator(m_strat, DEVICE)
    res  = ev.collect(test_loader)
    mets = ev.compute_metrics(res)
    strategy_results[strategy] = mets

compare_fusion_strategies(strategy_results, save_dir=CFG["save_dir"])


# ═══════════════════════════════════════════════════════════════
# CELL 11: ABLATION TEST (ROBUSTNESS TO VIEW CORRUPTION)
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 7: ABLATION / ROBUSTNESS TEST")
print("="*60)

ablation = AblationTester(model, DEVICE, save_dir=f"{CFG['save_dir']}/ablation")

print("\n  Testing: Gaussian noise corruption")
agg_gauss = ablation.run(test_loader, corruption="gaussian", n_batches=50)

print("\n  Testing: Zero-out (view completely missing)")
agg_zero  = ablation.run(test_loader, corruption="zero", n_batches=50)

print("\n  Testing: 50% feature masking")
agg_mask  = ablation.run(test_loader, corruption="mask50", n_batches=50)

print("""
  ── INTERPRETATION ──────────────────────────────────────
  When View i is corrupted:
    → aᵢ should DROP significantly (near 0)
    → Other weights should INCREASE to compensate
  This demonstrates Meta-Fusion's robustness advantage.
  Concatenation would NOT show this adaptive behaviour.
""")


# ═══════════════════════════════════════════════════════════════
# CELL 12: LATENT SPACE VISUALISATION
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 8: LATENT SPACE VISUALISATION (t-SNE & UMAP)")
print("="*60)

viz = LatentVisualiser(save_dir=f"{CFG['save_dir']}/latent_viz")

# t-SNE (always available)
viz.plot(test_results, run_name=f"{CFG['fusion_strategy']}_{DATASET_NAME}",
         method="tsne", n_samples=2000)

# UMAP (if installed)
try:
    viz.plot(test_results, run_name=f"{CFG['fusion_strategy']}_{DATASET_NAME}",
             method="umap", n_samples=2000)
except Exception as e:
    print(f"  [UMAP] Skipped: {e}")


# ═══════════════════════════════════════════════════════════════
# CELL 13: CROSS-DATASET GENERALISATION
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 9: CROSS-DATASET GENERALISATION")
print("="*60)

# Test the model trained on primary dataset on a different dataset
cross_dataset_results = {}

for ds_name in [k for k in datasets.keys() if k != DATASET_NAME]:
    print(f"\n  Testing generalisation → {ds_name}")
    lcol = LABEL_MAP.get(ds_name, "isFraud")
    if lcol not in datasets[ds_name].columns:
        print(f"  [Skip] No label column in {ds_name}")
        continue

    # preprocess with same config
    prep_cross = Preprocessor(
        label_col=lcol, tabular_size=CFG["tabular_dim"],
        seq_len=CFG["seq_len"], seq_features=CFG["seq_features"],
        node_feat_dim=CFG["node_feat_dim"], contextual_size=CFG["ctx_dim"],
        batch_size=CFG["batch_size"],
    )
    _, _, test_cross, _, _ = prep_cross.run(datasets[ds_name])

    ev_cross = Evaluator(model, DEVICE)
    res_cross = ev_cross.collect(test_cross)
    met_cross = ev_cross.compute_metrics(res_cross)
    cross_dataset_results[ds_name] = met_cross

print("\n  Cross-dataset AUC-ROC Summary:")
print("  " + "-"*40)
for ds, m in cross_dataset_results.items():
    print(f"  {ds:<15}: AUC-ROC = {m['auc_roc']:.4f}  AUC-PR = {m['auc_pr']:.4f}")


# ═══════════════════════════════════════════════════════════════
# CELL 14: PROGRESSIVE MULTI-DATASET TRAINING (OPTIONAL)
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 10: PROGRESSIVE MULTI-DATASET TRAINING")
print("="*60)

print("""
  To run progressive training across all 4 datasets:

  model_prog = MultiViewAutoencoder(**{...same CFG...})

  # Prepare loaders for all datasets
  dataset_loaders = []
  for ds_name, n_ep, lr_, freeze in [
      ("paysim",   20, 1e-3, False),   # Phase 1: largest dataset
      ("ieee_cis", 15, 5e-4, False),   # Phase 2: fine-tune
      ("ulb_cc",   10, 2e-4, True),    # Phase 3: adapt, freeze lower
      ("elliptic", 10, 2e-4, True),    # Phase 4: adapt
  ]:
      lcol = LABEL_MAP[ds_name]
      prep = Preprocessor(label_col=lcol, ...)
      tr, vl, _, cw, _ = prep.run(datasets[ds_name])
      dataset_loaders.append({
          "name": ds_name, "train_loader": tr, "val_loader": vl,
          "class_weights": cw, "n_epochs": n_ep, "lr": lr_,
          "freeze_lower_layers": freeze,
      })

  histories = progressive_train(model_prog, dataset_loaders,
                                device=DEVICE, save_dir=CFG["save_dir"])
""")


# ═══════════════════════════════════════════════════════════════
# CELL 15: FINAL SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════
print("\n" + "═"*65)
print("  FINAL RESULTS SUMMARY")
print("═"*65)
print(f"  Model         : MultiViewAutoencoder ({CFG['fusion_strategy']})")
print(f"  Primary Data  : {DATASET_NAME}")
print(f"  Latent Dim    : {CFG['latent_dim']}")
print(f"  Parameters    : {total_params:,}")
print()
print(f"  TEST METRICS (primary dataset):")
print(f"    AUC-ROC     : {metrics['auc_roc']:.4f}")
print(f"    AUC-PR      : {metrics['auc_pr']:.4f}")
print(f"    EER         : {metrics['eer']:.4f}")
print(f"    F1@OptThresh: {metrics['f1']:.4f}")
print(f"    Fisher FDR  : {metrics['fdr']:.4f}")
print()
print(f"  BEST FUSION STRATEGY: {max(strategy_results, key=lambda s: strategy_results[s].get('auc_roc', 0))}")
print("═"*65)
print("  All plots saved to:", CFG["save_dir"])
print("═"*65)
