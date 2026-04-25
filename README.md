# Multi-View Autoencoder — Financial Anomaly Detection
## Complete Project Guide for Google Colab

---

## 📁 Project Structure

```
financial_mvae/
├── main_colab.py              ← RUN THIS — full pipeline cell by cell
├── requirements.txt
│
├── data/
│   ├── data_loader.py         ← STEP 1: Dataset loading + EDA
│   └── preprocessing.py       ← STEP 2: Preprocessing + 4-View construction
│
├── models/
│   ├── encoders.py            ← STEP 3: All 4 encoder/decoder architectures
│   └── mvae_system.py         ← Full Multi-View AE + loss function
│
├── fusion/
│   └── meta_fusion.py         ← STEP 4/5: All 5 fusion strategies
│
├── training/
│   └── trainer.py             ← STEP 6: Training loop + KL annealing + WandB
│
└── evaluation/
    └── evaluator.py           ← STEP 7/8: Metrics + Ablation + t-SNE/UMAP
```

---

## 🚀 Colab Setup (Step by Step)

### Step 1: Install dependencies
```python
!pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
!pip install torch-geometric umap-learn imbalanced-learn wandb tqdm seaborn
```

### Step 2: Upload project files
Upload the entire `financial_mvae/` folder to your Google Drive or
directly to Colab via the Files panel.

### Step 3: Mount Drive and set path
```python
from google.colab import drive
drive.mount('/content/drive')
import sys
sys.path.insert(0, '/content/drive/MyDrive/financial_mvae')
```

### Step 4: Upload your datasets
Upload your 4 CSV files and update paths in `data/data_loader.py`:
```python
DATASET_PATHS = {
    "ieee_cis":  "/content/drive/MyDrive/data/train_transaction.csv",
    "paysim":    "/content/drive/MyDrive/data/paysim.csv",
    "ulb_cc":    "/content/drive/MyDrive/data/creditcard.csv",
    "elliptic":  "/content/drive/MyDrive/data/elliptic_txs_features.csv",
    ...
}
```

### Step 5: Run main_colab.py cell by cell

---

## 🏗️ Architecture Summary

```
INPUT DATA (4 views per transaction)
        │
┌───────┼──────────────────────────────────────┐
│  V1   │  V2          │  V3        │  V4       │
│Tabular│ Temporal Seq │ Graph Node │ Contextual│
│(64-d) │ (10×8)       │ (32-d)     │ (32-d)    │
└───────┴──────────────┴────────────┴───────────┘
        │              │            │            │
       E1             E2           E3           E4
   VAE+MLP       BiGRU-SDA    Relational    Sparse AE
        │              │            │            │
       z1             z2           z3           z4
   (128-d)         (128-d)      (128-d)      (128-d)
        │              │            │            │
        └──────────────┴────────────┴────────────┘
                              │
                    META-FUSION GATE
               [a1,a2,a3,a4] = softmax(MLP([z1;z2;z3;z4]))
               zf = a1·z1 + a2·z2 + a3·z3 + a4·z4
                              │
                         zf (128-d)
                              │
              ┌───────────────┼───────────────┐
             D1              D2              D3    D4
        Reconstruct      Reconstruct    Reconstruct Reconstruct
           View 1           View 2         View 3    View 4
```

---

## 📊 Outputs Generated

| File | Description |
|------|-------------|
| `outputs/eda/class_distribution.png` | Class imbalance across 4 datasets |
| `outputs/eda/fraud_rates.png` | Fraud rate comparison |
| `outputs/eda/correlation_ulb_cc.png` | Feature correlation heatmap |
| `outputs/training_curves_*.png` | Loss + AUC training curves |
| `outputs/eval/roc_pr_*.png` | ROC and Precision-Recall curves |
| `outputs/eval/confusion_matrix_*.png` | Confusion matrix |
| `outputs/fusion_comparison.png` | All 5 fusion strategies compared |
| `outputs/ablation/ablation_weights_*.png` | Gate weight shift under corruption |
| `outputs/latent_viz/tsne_*.png` | t-SNE latent space visualisation |
| `outputs/latent_viz/umap_*.png` | UMAP latent space visualisation |

---

## 📉 Loss Function

```
L_total = L_rec + λ_cons·L_cons + β·L_KL + λ_sparse·L_sparse + L_cls

L_rec    = 0.4·MSE(x1,D1(zf)) + 0.3·MSE(x2,D2(zf))
         + 0.15·MSE(x3,D3(zf)) + 0.15·BCE(x4,D4(zf))

L_cons   = Σ_{i<j} MSE(zᵢ, zⱼ)    ← cross-view alignment

L_KL     = -0.5 · Σ(1 + logσ² - μ² - σ²)   ← VAE regularisation
           β is annealed 0→1 over warmup_epochs

L_sparse = KL(ρ ∥ ρ̂)              ← sparsity in E4

L_cls    = BCE(anomaly_logit, labels)  ← with class weighting
```

---

## 🔬 Evaluation Metrics

| Category | Metric |
|----------|--------|
| Detection | AUC-ROC, AUC-PR, EER, F1@OptThreshold |
| Latent quality | Fisher's Discriminant Ratio |
| Fusion robustness | Gate weight shift under corruption |
| Visualisation | t-SNE / UMAP cluster separation |
| Cross-dataset | AUC-ROC on held-out dataset |

---

## ⚙️ Key Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `latent_dim` | 128 | Shared latent dimension |
| `fusion_strategy` | `combined` | Meta-Fusion + Transformer |
| `batch_size` | 256 | Increase to 512 if GPU RAM allows |
| `n_epochs` | 50 | Set to 10 for quick test |
| `warmup_epochs` | 10 | KL annealing warmup |
| `lambda_cons` | 0.1 | Cross-view consistency weight |
| `use_wandb` | False | Set True + login for WandB graphs |

---

## 📚 Datasets

| Dataset | Source | Label Col |
|---------|--------|-----------|
| IEEE-CIS Fraud | Kaggle: `ieee-fraud-detection` | `isFraud` |
| PaySim | Kaggle: `paysim1` | `isFraud` |
| ULB Credit Card | Kaggle: `creditcardfraud` | `Class` |
| Elliptic Bitcoin | Kaggle: `elliptic-bitcoin-dataset` | merge classes |

---

## 🎯 Quick Test (5 minutes on Colab GPU)

Change in `main_colab.py`:
```python
CFG = {
    ...
    "n_epochs": 5,          # fast test
    "batch_size": 512,      # faster on GPU
    "primary_dataset": "ulb_cc",  # smallest dataset
}
```
