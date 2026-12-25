import json
from sklearn.frozen import FrozenEstimator
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/processed/cicids2017_subset.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_BINS = 10


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        if mask.sum() > 0:
            acc_bin = y_true[mask].mean()
            conf_bin = probs[mask].mean()
            ece += (mask.sum() / n) * abs(acc_bin - conf_bin)
    return float(ece)


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    with open(MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)

    X = df[feature_cols]
    y = df["Binary_Label"]

    # Match exact holdout split from train_models.py
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Split X_train into fit / cal subsets for leak-free Platt calibration
    X_fit, X_cal, y_fit, y_cal = train_test_split(
        X_train, y_train, test_size=0.20, stratify=y_train, random_state=RANDOM_STATE
    )

    print("Training raw HGB, raw RF, and Platt-calibrated HGB...")
    hgb_raw = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.1, class_weight="balanced", random_state=RANDOM_STATE
    )
    hgb_raw.fit(X_train, y_train)

    rf_raw = RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        n_jobs=-1,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    rf_raw.fit(X_train, y_train)

    hgb_base = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.1, class_weight="balanced", random_state=RANDOM_STATE
    )
    hgb_base.fit(X_fit, y_fit)
    hgb_platt = CalibratedClassifierCV(FrozenEstimator(hgb_base), method="sigmoid")
    hgb_platt.fit(X_cal, y_cal)

    print("\n=== Part 1: In-Domain Probability Calibration (30,000 test flows) ===")
    cal_rows = []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    y_test_np = y_test.values
    models = [
        ("HGB (Raw)", hgb_raw, "#1c7ed6"),
        ("RF (Raw)", rf_raw, "#2b8a3e"),
        ("HGB (Platt Calibrated)", hgb_platt, "#f08c00"),
    ]

    for name, model, color in models:
        probs = model.predict_proba(X_test)[:, 1]
        brier = brier_score_loss(y_test_np, probs)
        ece = compute_ece(y_test_np, probs, n_bins=N_BINS)
        print(f"  {name:24s} | Brier: {brier:.5f} | ECE: {ece:.5f}")
        cal_rows.append(
            {
                "Section": "In-Domain Calibration",
                "Name": name,
                "Brier_Score": round(float(brier), 5),
                "ECE": round(float(ece), 5),
                "Error_Count": np.nan,
                "Mean_Conf_Correct": np.nan,
                "Mean_Conf_Wrong": np.nan,
                "Pct_Wrong_Over_90_Conf": np.nan,
            }
        )

        frac_pos, mean_pred = calibration_curve(y_test_np, probs, n_bins=N_BINS, strategy="uniform")
        ax1.plot(mean_pred, frac_pos, marker="o", color=color, label=f"{name} (ECE={ece:.4f})")

    ax1.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax1.set_title("Reliability Diagram (In-Domain Test Set)")
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Actual Fraction of ATTACK")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(alpha=0.3)

    # Part 2: Cross-day OOD Overconfidence (Train ONLY on Wednesday DoS + BENIGN)
    print("\n=== Part 2: OOD Overconfidence (Train: Wednesday DoS, Test: Friday) ===")
    wed = df[df["Source_File"].str.contains("Wednesday", case=False)]
    fri_ddos = df[df["Source_File"].str.contains("DDos", case=False)]
    fri_scan = df[df["Source_File"].str.contains("PortScan", case=False)]

    ood_clf = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.1, class_weight="balanced", random_state=RANDOM_STATE
    )
    ood_clf.fit(wed[feature_cols], wed["Binary_Label"])

    ood_names = []
    conf_correct_vals = []
    conf_wrong_vals = []

    for ood_name, part in [("Unseen Fri DDoS", fri_ddos), ("Unseen Fri PortScan", fri_scan)]:
        proba = ood_clf.predict_proba(part[feature_cols])
        preds = proba.argmax(axis=1)
        max_conf = proba.max(axis=1)
        y_true = part["Binary_Label"].values

        correct_mask = preds == y_true
        wrong_mask = ~correct_mask

        mean_corr = float(max_conf[correct_mask].mean()) if correct_mask.any() else 0.0
        mean_wrong = float(max_conf[wrong_mask].mean()) if wrong_mask.any() else 0.0
        pct_wrong_high = float((max_conf[wrong_mask] >= 0.90).mean() * 100) if wrong_mask.any() else 0.0

        print(
            f"  {ood_name:20s} | Errors: {int(wrong_mask.sum()):,} / {len(y_true):,} "
            f"| Conf (Correct): {mean_corr:.3f} | Conf (Wrong): {mean_wrong:.3f} "
            f"| Wrong w/ >=90% conf: {pct_wrong_high:.1f}%"
        )
        cal_rows.append(
            {
                "Section": "OOD Overconfidence",
                "Name": ood_name,
                "Brier_Score": np.nan,
                "ECE": np.nan,
                "Error_Count": int(wrong_mask.sum()),
                "Mean_Conf_Correct": round(mean_corr, 4),
                "Mean_Conf_Wrong": round(mean_wrong, 4),
                "Pct_Wrong_Over_90_Conf": round(pct_wrong_high, 2),
            }
        )
        ood_names.append(ood_name)
        conf_correct_vals.append(mean_corr)
        conf_wrong_vals.append(mean_wrong)

    x = np.arange(len(ood_names))
    width = 0.35
    b1 = ax2.bar(x - width / 2, conf_correct_vals, width, label="Correct Predictions", color="#2b8a3e")
    b2 = ax2.bar(x + width / 2, conf_wrong_vals, width, label="WRONG Predictions", color="#c92a2a")
    ax2.set_ylim(0, 1.12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ood_names)
    ax2.set_ylabel("Mean Max Predicted Probability")
    ax2.set_title("OOD Overconfidence on Unseen Attack Days")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    for container in (b1, b2):
        ax2.bar_label(container, fmt="%.3f", padding=3, fontsize=9)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "calibration_and_ood_confidence.png", dpi=150)
    plt.close()

    pd.DataFrame(cal_rows).to_csv(RESULTS_DIR / "calibration_results.csv", index=False)
    print("\nSaved results/calibration_results.csv and results/calibration_and_ood_confidence.png")


if __name__ == "__main__":
    main()