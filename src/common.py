"""Utilitaires communs : chemins, chargement des données, métriques."""
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"
for d in (DATA_DIR, FIG_DIR, RES_DIR, MODEL_DIR):
    d.mkdir(exist_ok=True)

SEED = 42
TARGET = "malignant"  # 1 = tumeur maligne (classe positive), 0 = bénigne


def load_data() -> pd.DataFrame:
    """Charge le jeu WDBC (UCI) et recode la cible : 1 = maligne."""
    raw = load_breast_cancer(as_frame=True)
    df = raw.frame.copy()
    # Dans scikit-learn : 0 = malignant, 1 = benign -> on inverse
    df[TARGET] = 1 - df.pop("target")
    df.to_csv(DATA_DIR / "wdbc.csv", index=False)
    return df


def split(df: pd.DataFrame):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def expected_calibration_error(y_true, prob, n_bins: int = 10) -> float:
    """ECE (Naeini et al., 2015) : écart moyen pondéré entre confiance et fréquence."""
    y_true = np.asarray(y_true)
    prob = np.asarray(prob)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(prob, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - prob[m].mean())
    return float(ece)


def binary_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                                 f1_score, precision_score, recall_score, roc_auc_score)
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, prob),
        "brier": brier_score_loss(y_true, prob),
        "ece": expected_calibration_error(y_true, prob),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
