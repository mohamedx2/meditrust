"""Analyse exploratoire des données (EDA)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from common import FIG_DIR, RES_DIR, TARGET, load_data

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
PALETTE = {0: "#2a9d8f", 1: "#e76f51"}
LABELS = {0: "Bénigne", 1: "Maligne"}


def main():
    df = load_data()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    summary = {
        "n_samples": int(len(df)),
        "n_features": int(X.shape[1]),
        "n_missing": int(df.isna().sum().sum()),
        "n_duplicates": int(df.duplicated().sum()),
        "n_malignant": int(y.sum()),
        "n_benign": int((1 - y).sum()),
    }

    # 1. Distribution des classes
    fig, ax = plt.subplots(figsize=(5, 3.6))
    counts = y.map(LABELS).value_counts().reindex(["Bénigne", "Maligne"])
    bars = ax.bar(counts.index, counts.values, color=[PALETTE[0], PALETTE[1]])
    ax.bar_label(bars, labels=[f"{v} ({v / len(y):.1%})" for v in counts.values])
    ax.set_ylabel("Nombre de patientes")
    ax.set_title("Distribution des classes (WDBC)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "01_class_distribution.png", dpi=200); plt.close(fig)

    # 2. Corrélation avec la cible
    corr_t = X.corrwith(y).sort_values(ascending=False)
    summary["top_corr_with_target"] = corr_t.head(10).round(3).to_dict()
    fig, ax = plt.subplots(figsize=(7, 8))
    sns.barplot(x=corr_t.values, y=corr_t.index, ax=ax,
                palette=["#e76f51" if v > 0 else "#2a9d8f" for v in corr_t.values], hue=corr_t.index, legend=False)
    ax.set_xlabel("Corrélation de Pearson avec la malignité")
    ax.set_title("Corrélation des 30 variables avec la cible")
    fig.tight_layout(); fig.savefig(FIG_DIR / "02_target_correlation.png", dpi=200); plt.close(fig)

    # 3. Matrice de corrélation (variables "mean")
    mean_cols = [c for c in X.columns if c.startswith("mean")]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(X[mean_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                ax=ax, annot_kws={"size": 7}, cbar_kws={"shrink": .8})
    ax.set_title("Matrice de corrélation des 10 variables « mean »")
    fig.tight_layout(); fig.savefig(FIG_DIR / "03_correlation_matrix.png", dpi=200); plt.close(fig)
    upper = X.corr().abs().where(np.triu(np.ones((30, 30), dtype=bool), k=1))
    summary["n_pairs_corr_gt_0.9"] = int((upper > 0.9).sum().sum())

    # 4. Distributions des 6 variables les plus discriminantes
    top6 = corr_t.abs().sort_values(ascending=False).index[:6]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, col in zip(axes.ravel(), top6):
        for cls in (0, 1):
            sns.kdeplot(X.loc[y == cls, col], ax=ax, fill=True, color=PALETTE[cls],
                        label=LABELS[cls], alpha=.45)
        ax.set_title(col); ax.set_xlabel(""); ax.set_ylabel("")
    axes[0, 0].legend()
    fig.suptitle("Densités des 6 variables les plus corrélées à la malignité")
    fig.tight_layout(); fig.savefig(FIG_DIR / "04_top_features_kde.png", dpi=200); plt.close(fig)

    # 5. Projection ACP 2D
    Z = StandardScaler().fit_transform(X)
    pca = PCA(n_components=10).fit(Z)
    P = pca.transform(Z)[:, :2]
    summary["pca_explained_var_2"] = float(pca.explained_variance_ratio_[:2].sum())
    summary["pca_explained_var_10"] = float(pca.explained_variance_ratio_.sum())
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for cls in (0, 1):
        m = (y == cls).values
        ax.scatter(P[m, 0], P[m, 1], s=14, alpha=.7, c=PALETTE[cls], label=LABELS[cls])
    ax.set_xlabel(f"CP1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"CP2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.set_title("Projection ACP des patientes"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / "05_pca.png", dpi=200); plt.close(fig)

    # Statistiques descriptives
    X.describe().T.round(3).to_csv(RES_DIR / "descriptive_stats.csv")
    (RES_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
