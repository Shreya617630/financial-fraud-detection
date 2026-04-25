"""
data/data_loader.py
Dataset loading + EDA for 4 financial fraud datasets.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Default dataset paths (override in main_colab.py or via env vars) ──────
DATASET_PATHS = {
    "ieee_cis":  os.getenv("IEEE_CIS_PATH",  "/content/drive/MyDrive/data/train_transaction.csv"),
    "paysim":    os.getenv("PAYSIM_PATH",    "/content/drive/MyDrive/data/paysim.csv"),
    "ulb_cc":    os.getenv("ULB_CC_PATH",    "/content/drive/MyDrive/data/creditcard.csv"),
    "elliptic":  os.getenv("ELLIPTIC_PATH",  "/content/drive/MyDrive/data/elliptic_txs_features.csv"),
}

LABEL_MAP = {
    "ieee_cis": "isFraud",
    "paysim":   "isFraud",
    "ulb_cc":   "Class",
    "elliptic": "isFraud",
}


# ═══════════════════════════════════════════════════════════════════════════
class DatasetLoader:
    """Load one or all financial fraud datasets with optional sampling."""

    def __init__(self, sample_size: int = 50_000, random_state: int = 42):
        self.sample_size   = sample_size
        self.random_state  = random_state

    # ── public ──────────────────────────────────────────────────────────────
    def load_all(self) -> dict[str, pd.DataFrame]:
        datasets = {}
        for name, path in DATASET_PATHS.items():
            df = self._load_one(name, path)
            if df is not None:
                datasets[name] = df
        if not datasets:
            print("  [DatasetLoader] No datasets found — generating synthetic data.")
            datasets = self._generate_synthetic_all()
        return datasets

    def load_one(self, name: str) -> pd.DataFrame:
        path = DATASET_PATHS.get(name)
        df   = self._load_one(name, path)
        if df is None:
            print(f"  [DatasetLoader] Generating synthetic data for '{name}'.")
            df = self._generate_synthetic(name)
        return df

    # ── private ─────────────────────────────────────────────────────────────
    def _load_one(self, name: str, path: str | None) -> pd.DataFrame | None:
        if path is None or not os.path.exists(path):
            return None
        try:
            df = pd.read_csv(path, low_memory=False)
            df = self._standardise_label(df, name)
            if self.sample_size and len(df) > self.sample_size:
                df = self._stratified_sample(df)
            print(f"  ✓ Loaded {name:<10}: {len(df):>7,} rows | "
                  f"fraud rate = {df['isFraud'].mean()*100:.2f}%")
            return df
        except Exception as exc:
            print(f"  [WARNING] Could not load {name}: {exc}")
            return None

    def _standardise_label(self, df: pd.DataFrame, name: str) -> pd.DataFrame:
        """Rename label column to 'isFraud' and binarise Elliptic labels."""
        label = LABEL_MAP.get(name, "isFraud")
        if label in df.columns and label != "isFraud":
            df = df.rename(columns={label: "isFraud"})
        if name == "elliptic" and "isFraud" in df.columns:
            # Elliptic: 1=illicit, 2=licit, unknown→drop
            df = df[df["isFraud"].isin([1, 2])].copy()
            df["isFraud"] = (df["isFraud"] == 1).astype(int)
        if "isFraud" not in df.columns:
            df["isFraud"] = 0
        df["isFraud"] = df["isFraud"].fillna(0).astype(int)
        return df

    def _stratified_sample(self, df: pd.DataFrame) -> pd.DataFrame:
        fraud     = df[df["isFraud"] == 1]
        legit     = df[df["isFraud"] == 0]
        n_fraud   = min(len(fraud), self.sample_size // 10)   # keep ≤10% fraud
        n_legit   = self.sample_size - n_fraud
        sampled   = pd.concat([
            fraud.sample(n=min(n_fraud, len(fraud)), random_state=self.random_state),
            legit.sample(n=min(n_legit, len(legit)), random_state=self.random_state),
        ]).sample(frac=1, random_state=self.random_state).reset_index(drop=True)
        return sampled

    # ── synthetic data fallback ─────────────────────────────────────────────
    def _generate_synthetic_all(self) -> dict[str, pd.DataFrame]:
        return {name: self._generate_synthetic(name) for name in DATASET_PATHS}

    def _generate_synthetic(self, name: str, n: int = 20_000) -> pd.DataFrame:
        rng        = np.random.default_rng(self.random_state)
        n_fraud    = int(n * 0.02)
        n_legit    = n - n_fraud
        labels     = np.array([1]*n_fraud + [0]*n_legit)
        rng.shuffle(labels)

        data = {f"V{i}": rng.normal(0, 1, n) for i in range(1, 29)}
        data["Amount"]  = rng.exponential(50, n)
        data["Time"]    = rng.uniform(0, 172800, n)
        data["isFraud"] = labels

        # Make fraud transactions look slightly different
        fraud_idx = labels == 1
        data["Amount"][fraud_idx] *= rng.uniform(2, 10, n_fraud)
        for k in ["V1", "V3", "V5", "V10"]:
            data[k][fraud_idx] += rng.normal(3, 1, n_fraud)

        df = pd.DataFrame(data)
        print(f"  ✓ Synthetic {name:<10}: {len(df):>7,} rows | "
              f"fraud rate = {df['isFraud'].mean()*100:.2f}%")
        return df


# ═══════════════════════════════════════════════════════════════════════════
def print_dataset_summary(datasets: dict[str, pd.DataFrame]) -> None:
    print("\n" + "─"*65)
    print(f"  {'Dataset':<12} {'Rows':>8} {'Cols':>6} {'Fraud':>8} {'Rate':>8}")
    print("─"*65)
    for name, df in datasets.items():
        n_fraud = df["isFraud"].sum()
        rate    = n_fraud / len(df) * 100
        print(f"  {name:<12} {len(df):>8,} {len(df.columns):>6} "
              f"{n_fraud:>8,} {rate:>7.2f}%")
    print("─"*65 + "\n")


# ═══════════════════════════════════════════════════════════════════════════
class EDAAnalyzer:
    """Exploratory data analysis — generates and saves plots."""

    def __init__(self, datasets: dict[str, pd.DataFrame], save_dir: str = "outputs/eda"):
        self.datasets = datasets
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def run_all(self) -> None:
        self.plot_class_distribution()
        self.plot_fraud_rates()
        self.plot_correlation("ulb_cc")
        self.plot_amount_distribution()
        print(f"  EDA plots saved to: {self.save_dir}/")

    # ── plots ────────────────────────────────────────────────────────────────
    def plot_class_distribution(self) -> None:
        fig, axes = plt.subplots(1, len(self.datasets), figsize=(5*len(self.datasets), 4))
        if len(self.datasets) == 1:
            axes = [axes]
        for ax, (name, df) in zip(axes, self.datasets.items()):
            counts = df["isFraud"].value_counts().sort_index()
            ax.bar(["Legit", "Fraud"], counts.values,
                   color=["#2196F3", "#F44336"], alpha=0.85, edgecolor="white")
            ax.set_title(name, fontweight="bold")
            ax.set_ylabel("Count")
            for i, v in enumerate(counts.values):
                ax.text(i, v + max(counts)*0.01, f"{v:,}", ha="center", fontsize=9)
        plt.suptitle("Class Distribution Across Datasets", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/class_distribution.png", dpi=150, bbox_inches="tight")
        plt.close()

    def plot_fraud_rates(self) -> None:
        names = list(self.datasets.keys())
        rates = [df["isFraud"].mean()*100 for df in self.datasets.values()]
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.barh(names, rates, color="#E91E63", alpha=0.8, edgecolor="white")
        ax.set_xlabel("Fraud Rate (%)")
        ax.set_title("Fraud Rate Comparison", fontsize=13, fontweight="bold")
        for bar, rate in zip(bars, rates):
            ax.text(rate + 0.05, bar.get_y() + bar.get_height()/2,
                    f"{rate:.2f}%", va="center", fontsize=10)
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/fraud_rates.png", dpi=150, bbox_inches="tight")
        plt.close()

    def plot_correlation(self, dataset_name: str) -> None:
        df = self.datasets.get(dataset_name)
        if df is None:
            return
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        num_cols = [c for c in num_cols if c != "isFraud"][:20]
        if not num_cols:
            return
        corr = df[num_cols].corr()
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(corr, cmap="coolwarm", center=0, square=True,
                    linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.8})
        ax.set_title(f"Feature Correlation — {dataset_name}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/correlation_{dataset_name}.png", dpi=150, bbox_inches="tight")
        plt.close()

    def plot_amount_distribution(self) -> None:
        fig, axes = plt.subplots(1, len(self.datasets), figsize=(5*len(self.datasets), 4))
        if len(self.datasets) == 1:
            axes = [axes]
        for ax, (name, df) in zip(axes, self.datasets.items()):
            amt_col = next((c for c in ["Amount", "amount", "TransactionAmt"] if c in df.columns), None)
            if amt_col is None:
                ax.text(0.5, 0.5, "No Amount col", transform=ax.transAxes, ha="center")
                ax.set_title(name)
                continue
            legit = np.log1p(df.loc[df["isFraud"]==0, amt_col].clip(0))
            fraud = np.log1p(df.loc[df["isFraud"]==1, amt_col].clip(0))
            ax.hist(legit, bins=50, alpha=0.6, color="#2196F3", label="Legit", density=True)
            ax.hist(fraud, bins=50, alpha=0.6, color="#F44336", label="Fraud", density=True)
            ax.set_title(name, fontweight="bold")
            ax.set_xlabel("log(1+Amount)")
            ax.legend(fontsize=8)
        plt.suptitle("Transaction Amount Distribution (log scale)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/amount_distribution.png", dpi=150, bbox_inches="tight")
        plt.close()
