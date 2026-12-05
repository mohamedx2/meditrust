"""Entraînement, comparaison des modèles et construction du système MediTrust.

Étapes :
  1. Optimisation (GridSearchCV, 5 plis stratifiés) de 6 modèles de référence.
  2. Validation croisée 10 plis et évaluation sur le jeu de test (20 %).
  3. MediTrust : ensemble à vote souple + calibration (Platt) +
     décision sélective à deux seuils (Bénigne / Maligne / Renvoi au médecin).
  4. Explicabilité : importance par permutation (globale) et occlusion (locale).
"""
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from common import (FIG_DIR, MODEL_DIR, RES_DIR, SEED, binary_metrics, load_data, split)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)

MAX_MISSED_MALIGNANT = 0.01   # au plus 1 % de tumeurs malignes classées « bénignes »
MAX_FALSE_ALARM = 0.01        # au plus 1 % de tumeurs bénignes classées « malignes »


def pipe(model):
    return Pipeline([("scaler", StandardScaler()), ("clf", model)])


CANDIDATES = {
    "Régression logistique": (pipe(LogisticRegression(max_iter=5000)),
                              {"clf__C": [0.01, 0.1, 1, 10, 100]}),
    "k-NN": (pipe(KNeighborsClassifier()),
             {"clf__n_neighbors": [3, 5, 7, 9, 11, 15], "clf__weights": ["uniform", "distance"]}),
    "SVM (RBF)": (pipe(SVC(probability=True, random_state=SEED)),
                  {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.001]}),
    "Random Forest": (pipe(RandomForestClassifier(random_state=SEED, n_jobs=-1)),
                      {"clf__n_estimators": [200, 500], "clf__max_depth": [None, 5, 10],
                       "clf__max_features": ["sqrt", 0.3]}),
    "XGBoost": (pipe(XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=-1)),
                {"clf__n_estimators": [200, 400], "clf__max_depth": [2, 3, 4],
                 "clf__learning_rate": [0.05, 0.1]}),
    "MLP": (pipe(MLPClassifier(max_iter=3000, early_stopping=False, random_state=SEED)),
            {"clf__hidden_layer_sizes": [(16,), (32,), (32, 16)], "clf__alpha": [1e-4, 1e-2, 1]}),
}


def selective_thresholds(y, p):
    """Choisit (t_bas, t_haut) sur les prédictions hors-plis du jeu d'entraînement.

    t_bas  : plus grand seuil tel que ≤ 1 % des malignes aient p < t_bas  (décision « Bénigne »)
    t_haut : plus petit seuil tel que ≤ 1 % des bénignes aient p > t_haut (décision « Maligne »)
    Entre les deux : renvoi au médecin.
    """
    y, p = np.asarray(y), np.asarray(p)
    pm, pb = np.sort(p[y == 1]), np.sort(p[y == 0])
    k_m = int(np.floor(MAX_MISSED_MALIGNANT * len(pm)))  # nb de malignes tolérées sous t_bas
    k_b = int(np.floor(MAX_FALSE_ALARM * len(pb)))
    t_low = float(pm[k_m])            # la (k_m+1)-ème plus faible proba maligne
    t_high = float(pb[len(pb) - 1 - k_b])
    t_low, t_high = min(t_low, 0.5), max(t_high, 0.5)
    return t_low, t_high


def selective_decide(p, t_low, t_high):
    return np.where(p < t_low, 0, np.where(p > t_high, 1, -1))  # -1 = renvoi


def selective_report(y, p, t_low, t_high):
    y, p = np.asarray(y), np.asarray(p)
    d = selective_decide(p, t_low, t_high)
    acc_mask = d != -1
    errors = int(((d != y) & acc_mask).sum())
    return {
        "t_low": t_low, "t_high": t_high,
        "coverage": float(acc_mask.mean()),
        "n_auto": int(acc_mask.sum()), "n_referred": int((~acc_mask).sum()),
        "accuracy_on_auto": float((d[acc_mask] == y[acc_mask]).mean()),
        "errors_on_auto": errors,
        "missed_malignant_auto": int(((d == 0) & (y == 1)).sum()),
        "false_alarm_auto": int(((d == 1) & (y == 0)).sum()),
        "errors_if_no_abstention": int(((p >= 0.5).astype(int) != y).sum()),
        "referred_that_were_errors": int((((p >= 0.5).astype(int) != y) & ~acc_mask).sum()),
    }


def risk_coverage(y, p):
    """Courbe risque-couverture : on rejette progressivement les cas les moins confiants."""
    y, p = np.asarray(y), np.asarray(p)
    conf = np.maximum(p, 1 - p)
    order = np.argsort(-conf)
    err = ((p >= 0.5).astype(int) != y)[order]
    n = np.arange(1, len(y) + 1)
    return n / len(y), np.cumsum(err) / n


def main():
    t0 = time.time()
    df = load_data()
    X_tr, X_te, y_tr, y_te = split(df)
    feats = list(X_tr.columns)
    print(f"Train : {X_tr.shape}, Test : {X_te.shape}")

    cv5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv10 = StratifiedKFold(10, shuffle=True, random_state=SEED)

    best, rows, cv_scores, test_probs = {}, [], {}, {}
    for name, (est, grid) in CANDIDATES.items():
        t = time.time()
        gs = GridSearchCV(est, grid, scoring="roc_auc", cv=cv5, n_jobs=-1).fit(X_tr, y_tr)
        best[name] = gs.best_estimator_
        cvr = cross_validate(gs.best_estimator_, X_tr, y_tr, cv=cv10,
                             scoring=["accuracy", "recall", "roc_auc", "f1"], n_jobs=-1)
        cv_scores[name] = cvr["test_accuracy"]
        p = gs.best_estimator_.predict_proba(X_te)[:, 1]
        test_probs[name] = p
        m = binary_metrics(y_te, p)
        rows.append({"model": name,
                     "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
                     "cv_accuracy_mean": cvr["test_accuracy"].mean(),
                     "cv_accuracy_std": cvr["test_accuracy"].std(),
                     "cv_recall_mean": cvr["test_recall"].mean(),
                     "cv_auc_mean": cvr["test_roc_auc"].mean(),
                     "cv_f1_mean": cvr["test_f1"].mean(),
                     **{f"test_{k}": v for k, v in m.items()},
                     "fit_time_s": time.time() - t})
        print(f"  {name:22s} CV acc={cvr['test_accuracy'].mean():.4f}  test acc={m['accuracy']:.4f} "
              f"AUC={m['roc_auc']:.4f} recall={m['recall']:.4f}  ({time.time() - t:.1f}s)")

    # ---------------- MediTrust : ensemble calibré + abstention ----------------
    members = ["Régression logistique", "SVM (RBF)", "Random Forest", "XGBoost", "MLP"]
    voting = VotingClassifier([(n, best[n]) for n in members], voting="soft", n_jobs=-1)
    meditrust = CalibratedClassifierCV(voting, method="sigmoid", cv=cv5)

    # Prédictions hors-plis sur l'entraînement -> choix des seuils sans toucher au test
    oof = cross_val_predict(meditrust, X_tr, y_tr, cv=cv10, method="predict_proba", n_jobs=-1)[:, 1]
    t_low, t_high = selective_thresholds(y_tr, oof)
    meditrust.fit(X_tr, y_tr)
    p_mt = meditrust.predict_proba(X_te)[:, 1]
    test_probs["MediTrust (ensemble calibré)"] = p_mt
    m = binary_metrics(y_te, p_mt)
    cv_scores["MediTrust (ensemble calibré)"] = np.array(
        [((oof[te] >= .5) == y_tr.values[te]).mean() for _, te in cv10.split(X_tr, y_tr)])
    rows.append({"model": "MediTrust (ensemble calibré)", "best_params": {"membres": members,
                 "calibration": "Platt (sigmoïde), 5 plis"},
                 "cv_accuracy_mean": cv_scores["MediTrust (ensemble calibré)"].mean(),
                 "cv_accuracy_std": cv_scores["MediTrust (ensemble calibré)"].std(),
                 "cv_recall_mean": float(((oof >= .5) & (y_tr == 1)).sum() / y_tr.sum()),
                 "cv_auc_mean": float(roc_auc_score(y_tr, oof)),
                 "cv_f1_mean": float(f1_score(y_tr, oof >= .5)),
                 **{f"test_{k}": v for k, v in m.items()}, "fit_time_s": None})

    sel_train = selective_report(y_tr, oof, t_low, t_high)
    sel_test = selective_report(y_te, p_mt, t_low, t_high)
    print(f"\nMediTrust test : acc={m['accuracy']:.4f} AUC={m['roc_auc']:.4f} ECE={m['ece']:.4f}")
    print(f"Seuils sélectifs : t_bas={t_low:.3f}, t_haut={t_high:.3f}")
    print("Sélectif (test) :", sel_test)

    results = pd.DataFrame(rows)
    results.to_csv(RES_DIR / "model_comparison.csv", index=False)

    # ---------------- Figures ----------------
    names = list(test_probs)
    colors = sns.color_palette("tab10", len(names))

    # Boxplot des scores CV
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.boxplot(data=pd.DataFrame(cv_scores), ax=ax, palette=colors)
    ax.set_ylabel("Accuracy (validation croisée 10 plis)")
    ax.set_title("Stabilité des modèles en validation croisée")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "06_cv_boxplot.png", dpi=200); plt.close(fig)

    # Courbes ROC
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for n, c in zip(names, colors):
        fpr, tpr, _ = roc_curve(y_te, test_probs[n])
        auc = results.loc[results.model == n, "test_roc_auc"].item()
        ax.plot(fpr, tpr, color=c, lw=2 if "MediTrust" in n else 1.2, label=f"{n} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set_xlabel("Taux de faux positifs (1 - spécificité)"); ax.set_ylabel("Sensibilité")
    ax.set_title("Courbes ROC sur le jeu de test"); ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(-.01, .4); ax.set_ylim(.6, 1.01)
    fig.tight_layout(); fig.savefig(FIG_DIR / "07_roc_curves.png", dpi=200); plt.close(fig)

    # Matrices de confusion
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, n in zip(axes.ravel(), names):
        cm = confusion_matrix(y_te, (test_probs[n] >= .5).astype(int))
        ConfusionMatrixDisplay(cm, display_labels=["Bénigne", "Maligne"]).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(n, fontsize=10)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Matrices de confusion (seuil 0,5) sur le jeu de test")
    fig.tight_layout(); fig.savefig(FIG_DIR / "08_confusion_matrices.png", dpi=200); plt.close(fig)

    # Calibration
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for n, c in zip(names, colors):
        if n in ("k-NN",):
            continue
        fy, fx = calibration_curve(y_te, test_probs[n], n_bins=6, strategy="quantile")
        ax.plot(fx, fy, "o-", color=c, ms=4, lw=2 if "MediTrust" in n else 1, label=n)
    ax.plot([0, 1], [0, 1], "k--", lw=.8, label="Calibration parfaite")
    ax.set_xlabel("Probabilité prédite (maligne)"); ax.set_ylabel("Fréquence observée")
    ax.set_title("Diagrammes de fiabilité (calibration)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "09_calibration.png", dpi=200); plt.close(fig)

    # Courbe risque-couverture + histogramme des probabilités avec zones de décision
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    cov, risk = risk_coverage(y_te, p_mt)
    axes[0].plot(cov, risk * 100, color="#264653", lw=2)
    axes[0].axvline(sel_test["coverage"], color="#e76f51", ls="--",
                    label=f"Point MediTrust : couverture {sel_test['coverage']:.1%}")
    axes[0].set_xlabel("Couverture (part des cas décidés automatiquement)")
    axes[0].set_ylabel("Taux d'erreur sur les cas décidés (%)")
    axes[0].set_title("Compromis risque-couverture (test)"); axes[0].legend()
    bins = np.linspace(0, 1, 41)
    axes[1].hist(p_mt[y_te == 0], bins=bins, alpha=.7, color="#2a9d8f", label="Bénigne (réel)")
    axes[1].hist(p_mt[y_te == 1], bins=bins, alpha=.7, color="#e76f51", label="Maligne (réel)")
    axes[1].axvspan(t_low, t_high, color="#f4a261", alpha=.25, label="Zone de renvoi au médecin")
    axes[1].set_yscale("log"); axes[1].set_xlabel("P(maligne) prédite par MediTrust")
    axes[1].set_ylabel("Nombre de cas (échelle log)"); axes[1].set_title("Zones de décision de MediTrust")
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "10_selective_prediction.png", dpi=200); plt.close(fig)

    # Explicabilité globale : importance par permutation (sur le test)
    pi = permutation_importance(meditrust, X_te, y_te, scoring="roc_auc", n_repeats=30,
                                random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"feature": feats, "importance": pi.importances_mean, "std": pi.importances_std}) \
        .sort_values("importance", ascending=False)
    imp.to_csv(RES_DIR / "permutation_importance.csv", index=False)
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.feature, top.importance, xerr=top["std"], color="#264653")
    ax.set_xlabel("Baisse moyenne de l'AUC quand la variable est permutée")
    ax.set_title("Importance globale des variables (MediTrust)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "11_permutation_importance.png", dpi=200); plt.close(fig)

    # Explicabilité locale : occlusion par la médiane
    medians = X_tr.median()

    def local_explain(x_row):
        base = meditrust.predict_proba(x_row.to_frame().T)[0, 1]
        Xo = pd.DataFrame(np.repeat(x_row.values[None, :], len(feats), 0), columns=feats)
        for i, f in enumerate(feats):
            Xo.iloc[i, i] = medians[f]
        return base, base - meditrust.predict_proba(Xo)[:, 1]

    referred_idx = np.where(selective_decide(p_mt, t_low, t_high) == -1)[0]
    examples = {"maligne_confiante": int(np.argmax(p_mt)),
                "renvoi_medecin": int(referred_idx[0]) if len(referred_idx) else int(np.argmin(abs(p_mt - .5)))}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (lab, i) in zip(axes, examples.items()):
        base, contrib = local_explain(X_te.iloc[i])
        s = pd.Series(contrib, index=feats)
        s = s.reindex(s.abs().sort_values(ascending=False).index[:8]).iloc[::-1]
        ax.barh(s.index, s.values, color=["#e76f51" if v > 0 else "#2a9d8f" for v in s.values])
        ax.axvline(0, color="k", lw=.8)
        ax.set_title(f"Patiente test #{i} — P(maligne)={base:.2f} — réel : "
                     f"{'Maligne' if y_te.iloc[i] else 'Bénigne'}", fontsize=10)
        ax.set_xlabel("Contribution à P(maligne) (occlusion par la médiane)")
    fig.suptitle("Explications locales : à gauche un cas sûr, à droite un cas renvoyé au médecin")
    fig.tight_layout(); fig.savefig(FIG_DIR / "12_local_explanations.png", dpi=200); plt.close(fig)

    # ---------------- Sauvegarde ----------------
    bundle = {"model": meditrust, "t_low": t_low, "t_high": t_high, "features": feats,
              "medians": medians.to_dict(), "q05": X_tr.quantile(.05).to_dict(),
              "q95": X_tr.quantile(.95).to_dict(),
              "examples": X_te.assign(label=y_te.values).head(40).to_dict(orient="records")}
    joblib.dump(bundle, MODEL_DIR / "meditrust.joblib")
    summary = {"t_low": t_low, "t_high": t_high, "selective_train_oof": sel_train,
               "selective_test": sel_test, "meditrust_test": m, "members": members,
               "local_examples": examples, "n_train": len(X_tr), "n_test": len(X_te),
               "runtime_s": time.time() - t0}
    (RES_DIR / "meditrust_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                               default=float), encoding="utf-8")
    print(f"\nTerminé en {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
