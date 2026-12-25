import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/processed/cicids2017_subset.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET_FPR = 0.05  # Allow 5% false positive rate on benign traffic


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    with open(MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)

    # Split BENIGN into train / val (for threshold calibration) / test
    benign_df = df[df["Attack_Family"] == "BENIGN"].copy()
    attack_df = df[df["Attack_Family"] != "BENIGN"].copy()

    ben_train, ben_temp = train_test_split(
        benign_df, test_size=0.30, random_state=RANDOM_STATE
    )
    ben_val, ben_test = train_test_split(
        ben_temp, test_size=0.50, random_state=RANDOM_STATE
    )

    # Fit scaler strictly on benign training flows (zero leakage)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(ben_train[feature_cols])
    X_val_ben = scaler.transform(ben_val[feature_cols])
    X_test_ben = scaler.transform(ben_test[feature_cols])

    print(f"Training IsolationForest on {len(ben_train):,} BENIGN-only flows...")
    iso = IsolationForest(
        n_estimators=200,
        max_samples=512,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iso.fit(X_train)

    # Higher score = more anomalous (negate scikit-learn's score_samples)
    val_scores = -iso.score_samples(X_val_ben)
    threshold = float(np.quantile(val_scores, 1.0 - TARGET_FPR))
    print(f"Calibrated anomaly threshold at {TARGET_FPR*100:.0f}% target FPR: {threshold:.4f}")

    # Evaluate on unseen test set: held-out BENIGN + all ATTACK families
    test_combined = pd.concat([ben_test, attack_df], ignore_index=True)
    X_test_all = scaler.transform(test_combined[feature_cols])
    all_scores = -iso.score_samples(X_test_all)
    y_true = test_combined["Binary_Label"].values
    y_pred = (all_scores >= threshold).astype(int)

    roc_auc = roc_auc_score(y_true, all_scores)
    pr_auc = average_precision_score(y_true, all_scores)
    actual_fpr = float((all_scores[: len(ben_test)] >= threshold).mean())
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)

    print("\n=== Unsupervised Zero-Day Overall Performance ===")
    print(f"ROC-AUC:    {roc_auc:.4f}")
    print(f"PR-AUC:     {pr_auc:.4f}")
    print(f"Actual FPR: {actual_fpr:.4f} (on held-out BENIGN)")
    print(f"Precision:  {prec:.4f} | Overall Attack Recall: {rec:.4f}")

    # Per-attack-family detection rate (Recall)
    print("\n=== Per-Family Zero-Day Detection Rate (at ~5% FPR) ===")
    rows = []
    for family in ["DoS", "DDoS", "PortScan"]:
        fam_mask = (test_combined["Attack_Family"] == family).values
        fam_rate = float(y_pred[fam_mask].mean())
        print(f"{family:10s} | Detected: {fam_rate*100:5.1f}% ({int(y_pred[fam_mask].sum()):,} / {int(fam_mask.sum()):,})")
        rows.append(
            {
                "Attack_Family": family,
                "Flows_Tested": int(fam_mask.sum()),
                "Detected_Count": int(y_pred[fam_mask].sum()),
                "Detection_Rate": round(fam_rate, 4),
                "ROC_AUC_Overall": round(roc_auc, 4),
                "PR_AUC_Overall": round(pr_auc, 4),
                "Actual_FPR": round(actual_fpr, 4),
            }
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "zero_day_detection.csv", index=False)

    # Bar chart of zero-day detection rates by family
    plt.figure(figsize=(7, 5))
    bars = plt.bar(
        res_df["Attack_Family"],
        res_df["Detection_Rate"] * 100,
        color=["#d9480f", "#1c7ed6", "#5f3dc4"],
    )
    plt.ylim(0, 108)
    plt.ylabel("Detection Rate / Recall (%)")
    plt.title(f"Unsupervised Zero-Day Detection (IsolationForest, ~{actual_fpr*100:.1f}% FPR)")
    for bar, val in zip(bars, res_df["Detection_Rate"] * 100):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val:.1f}%", ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "zero_day_detection_rates.png", dpi=150)
    plt.close()

    print(f"\nSaved results/zero_day_detection.csv and results/zero_day_detection_rates.png")


if __name__ == "__main__":
    main()