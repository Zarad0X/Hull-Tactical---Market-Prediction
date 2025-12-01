"""Quick dataset visualization helpers for the Hull Tactical project.

Saves plots into the repository `plots/` directory (alongside `data/`).
Usage:
    python utils/visualize_data.py

Dependencies:
    pip install polars pandas matplotlib seaborn

The script locates `data/` relative to the project (`market_pred/data`).
"""
from pathlib import Path
import sys

# friendly import messages
try:
    import polars as pl
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
except Exception as e:
    print("Missing Python plotting/data packages. Install with:")
    print("  pip install polars pandas matplotlib seaborn")
    raise


# Paths: utils/ is inside project; data/ is at project root (one level up from utils)
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
OUT_DIR = BASE / "plots"
OUT_DIR.mkdir(exist_ok=True)


def load_csv(name: str) -> pl.DataFrame:
    p = DATA_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Expected data file not found: {p}")
    return pl.read_csv(p)


def to_pd(df: pl.DataFrame) -> pd.DataFrame:
    return df.to_pandas()


def plot_target_distribution(train_pd: pd.DataFrame, target_col: str):
    plt.figure(figsize=(8, 5))
    sns.histplot(train_pd[target_col].dropna(), bins=100, kde=True)
    plt.title(f"Train {target_col} distribution")
    plt.xlabel(target_col)
    plt.tight_layout()
    f = OUT_DIR / "target_hist.png"
    plt.savefig(f)
    print("Saved:", f)
    plt.close()


def plot_target_over_time(train_pd: pd.DataFrame, target_col: str):
    if "date_id" not in train_pd.columns:
        return
    t = train_pd.dropna(subset=[target_col]).sort_values("date_id")
    plt.figure(figsize=(10, 4))
    plt.plot(t["date_id"], t[target_col], marker=".", linestyle="-", alpha=0.6)
    plt.title("Target over date_id (train)")
    plt.xlabel("date_id")
    plt.ylabel(target_col)
    plt.tight_layout()
    f = OUT_DIR / "target_time.png"
    plt.savefig(f)
    print("Saved:", f)
    plt.close()


def plot_missing(train_pd: pd.DataFrame):
    miss = train_pd.isna().mean().sort_values(ascending=False)
    plt.figure(figsize=(8, max(4, 0.02 * len(miss))))
    sns.barplot(x=miss.values, y=miss.index)
    plt.title("Fraction missing (train)")
    plt.xlabel("fraction missing")
    plt.tight_layout()
    f = OUT_DIR / "missing_train.png"
    plt.savefig(f)
    print("Saved:", f)
    plt.close()


def plot_corr_heatmap(train_pd: pd.DataFrame, max_cols: int = 40):
    numeric = train_pd.select_dtypes(include=[np.number]).copy()
    if numeric.shape[1] <= 1:
        return
    cols = [c for c in numeric.columns if c != "date_id"]
    cols = cols[:max_cols]
    corr = numeric[cols].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="RdBu_r", center=0, fmt=".2f", annot=False)
    plt.title("Correlation (subset)")
    plt.tight_layout()
    f = OUT_DIR / "corr_heatmap.png"
    plt.savefig(f)
    print("Saved:", f)
    plt.close()


def plot_top_feature_scatter(train_pd: pd.DataFrame, target_col: str, n_top: int = 6):
    if target_col not in train_pd.columns:
        return
    corrs = train_pd.corr()[target_col].abs().sort_values(ascending=False)
    top_feats = [c for c in corrs.index if c != target_col][:n_top]
    for feat in top_feats:
        plt.figure(figsize=(6, 4))
        sns.scatterplot(x=train_pd[feat], y=train_pd[target_col], alpha=0.4, s=10)
        plt.title(f"{feat} vs {target_col} (scatter)")
        plt.xlabel(feat)
        plt.ylabel(target_col)
        plt.tight_layout()
        f = OUT_DIR / f"scatter_{feat}_vs_target.png"
        plt.savefig(f)
        print("Saved:", f)
        plt.close()


def main():
    print("DATA_DIR:", DATA_DIR)
    print("OUT_DIR:", OUT_DIR)

    train = load_csv("train.csv")
    print("train shape:", train.shape)

    # pick a reasonable target column name if present
    for cand in ("market_forward_excess_returns", "target", "forward_returns", "lagged_forward_returns"):
        if cand in train.columns:
            target_col = cand
            break
    else:
        # fallback to last numeric-like column
        target_col = train.columns[-1]

    print("using target column:", target_col)

    train_pd = to_pd(train)

    # produce plots (train only)
    plot_target_distribution(train_pd, target_col)
    plot_target_over_time(train_pd, target_col)
    plot_missing(train_pd)
    plot_corr_heatmap(train_pd)
    plot_top_feature_scatter(train_pd, target_col)

    print("All plots created in:", OUT_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Error while visualizing:", exc)
        sys.exit(1)
