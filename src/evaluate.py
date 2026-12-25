import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/processed/cicids2017_subset.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    with open(MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)

    X = df[feature_cols]
    y_bin = df["Binary_Label"]
    y_multi = df["Attack_Family"]

    # Match the exact split used in train_models.py
    _, X_test_bin, _, y_test_bin = train_test_split(
        X, y_bin, test_size=0.20, stratify=y_bin, random_state=RANDOM_STATE
    )
    _, X_test_multi, _, y_test_multi = train_test_split(
        X, y_multi, test_size=0.20, stratify=y_multi, random_state=RANDOM_STATE
    )

    bin_model = joblib.load(MODELS_DIR / "best_binary_model.joblib")
    multi_model = joblib.load(MODELS_DIR / "best_multiclass_model.joblib")

    # 1. Binary Confusion Matrix
    y_pred_bin = bin_model.predict(X_test_bin)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test_bin, y_pred_bin, display_labels=["BENIGN", "ATTACK"], cmap="Blues", ax=ax
    )
    ax.set_title("Binary Confusion Matrix (Best Model)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix_binary.png", dpi=150)
    plt.close()

    # 2. Binary ROC Curve
    y_proba_bin = bin_model.predict_proba(X_test_bin)[:, 1]
    auc = roc_auc_score(y_test_bin, y_proba_bin)
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test_bin, y_proba_bin, ax=ax, name=f"Best Binary (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random Guess")
    ax.set_title("Binary ROC Curve")
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "roc_curve_binary.png", dpi=150)
    plt.close()

    # 3. Multi-class Confusion Matrix + Classification Report
    y_pred_multi = multi_model.predict(X_test_multi)
    print("\n=== Multi-class Classification Report ===")
    print(classification_report(y_test_multi, y_pred_multi, digits=4))

    labels = sorted(y_multi.unique())
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test_multi, y_pred_multi, labels=labels, cmap="Greens", ax=ax
    )
    ax.set_title("Multi-class Confusion Matrix (Attack Families)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix_multiclass.png", dpi=150)
    plt.close()

    # 4. Top 15 Feature Importances (from RandomForest multi-class model)
    if hasattr(multi_model, "feature_importances_"):
        importances = pd.Series(multi_model.feature_importances_, index=feature_cols)
        top15 = importances.sort_values(ascending=True).tail(15)

        plt.figure(figsize=(9, 6))
        top15.plot(kind="barh", color="#1f77b4")
        plt.title("Top 15 Most Important Network Flow Features (Random Forest)")
        plt.xlabel("Relative Importance")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "feature_importance_top15.png", dpi=150)
        plt.close()

        print("=== Top 10 Features ===")
        print(top15.sort_values(ascending=False).head(10).round(4).to_string())

    # 5. RESEARCH BONUS: Cross-Day Generalization Stress Test
    # Train ONLY on Wednesday (BENIGN + DoS), test on Friday DDoS and Friday PortScan
    print("\n=== Cross-Day Generalization Test (Train: Wednesday DoS) ===")
    wed = df[df["Source_File"].str.contains("Wednesday", case=False)]
    fri_ddos = df[df["Source_File"].str.contains("DDos", case=False)]
    fri_scan = df[df["Source_File"].str.contains("PortScan", case=False)]

    cross_clf = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.1, class_weight="balanced", random_state=RANDOM_STATE
    )
    cross_clf.fit(wed[feature_cols], wed["Binary_Label"])

    summary = []
    # In-domain reference (same-day random split result)
    summary.append(("Same-Day Random Split", f1_score(y_test_bin, y_pred_bin, average="macro"), recall_score(y_test_bin, y_pred_bin)))

    for name, test_part in [("Unseen Fri DDoS", fri_ddos), ("Unseen Fri PortScan", fri_scan)]:
        preds = cross_clf.predict(test_part[feature_cols])
        f1_val = f1_score(test_part["Binary_Label"], preds, average="macro", zero_division=0)
        rec_val = recall_score(test_part["Binary_Label"], preds, zero_division=0)
        print(f"{name:22s} | Macro-F1: {f1_val:.4f} | Attack Recall: {rec_val:.4f}")
        summary.append((name, f1_val, rec_val))

    # Save cross-day comparison chart
    names = [s[0] for s in summary]
    f1_scores = [s[1] for s in summary]
    rec_scores = [s[2] for s in summary]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, f1_scores, width, label="Macro-F1", color="#1c7ed6")
    ax.bar(x + width / 2, rec_scores, width, label="Attack Recall", color="#e8590c")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Score")
    ax.set_title("Same-Day Split vs. Unseen Cross-Day Attack Detection")
    ax.legend()
    for i, (f, r) in enumerate(zip(f1_scores, rec_scores)):
        ax.text(i - width / 2, f + 0.02, f"{f:.3f}", ha="center", fontsize=9)
        ax.text(i + width / 2, r + 0.02, f"{r:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "cross_day_generalization.png", dpi=150)
    plt.close()

    print(f"\nSaved all evaluation plots to {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()