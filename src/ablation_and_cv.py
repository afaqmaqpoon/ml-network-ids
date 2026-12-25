import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

DATA_PATH = Path("data/processed/cicids2017_subset.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def run_cross_validation(X: pd.DataFrame, y_bin: pd.Series, y_multi: pd.Series) -> dict:
    print("=" * 65)
    print("PART 1: 5-FOLD STRATIFIED CROSS-VALIDATION (STABILITY CHECK)")
    print("=" * 65)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    bin_clf = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.1, class_weight="balanced", random_state=RANDOM_STATE
    )
    bin_scores = cross_val_score(bin_clf, X, y_bin, cv=cv, scoring="f1_macro", n_jobs=-1)
    print(f"Binary (HistGradientBoosting)  | Macro-F1: {bin_scores.mean():.4f} +/- {bin_scores.std():.4f}")

    multi_clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        n_jobs=-1,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    multi_scores = cross_val_score(multi_clf, X, y_multi, cv=cv, scoring="f1_macro", n_jobs=-1)
    print(f"Multi-class (RandomForest)     | Macro-F1: {multi_scores.mean():.4f} +/- {multi_scores.std():.4f}")

    return {
        "bin_cv_mean": float(bin_scores.mean()),
        "bin_cv_std": float(bin_scores.std()),
        "multi_cv_mean": float(multi_scores.mean()),
        "multi_cv_std": float(multi_scores.std()),
    }


def evaluate_port_setting(df: pd.DataFrame, cols: list[str], setting_name: str) -> list[dict]:
    X = df[cols]
    y_bin = df["Binary_Label"]
    y_multi = df["Attack_Family"]

    # Same-day binary
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_bin, test_size=0.20, stratify=y_bin, random_state=RANDOM_STATE
    )
    bin_clf = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.1, class_weight="balanced", random_state=RANDOM_STATE
    )
    bin_clf.fit(X_tr, y_tr)
    bin_pred = bin_clf.predict(X_te)
    bin_f1 = f1_score(y_te, bin_pred, average="macro")
    bin_rec = recall_score(y_te, bin_pred)

    # Same-day multi-class
    X_tr_m, X_te_m, y_tr_m, y_te_m = train_test_split(
        X, y_multi, test_size=0.20, stratify=y_multi, random_state=RANDOM_STATE
    )
    multi_clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        n_jobs=-1,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    multi_clf.fit(X_tr_m, y_tr_m)
    multi_pred = multi_clf.predict(X_te_m)
    multi_f1 = f1_score(y_te_m, multi_pred, average="macro")

    # Cross-day (Train: Wednesday DoS + BENIGN)
    wed = df[df["Source_File"].str.contains("Wednesday", case=False)]
    fri_ddos = df[df["Source_File"].str.contains("DDos", case=False)]
    fri_scan = df[df["Source_File"].str.contains("PortScan", case=False)]

    cross_clf = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.1, class_weight="balanced", random_state=RANDOM_STATE
    )
    cross_clf.fit(wed[cols], wed["Binary_Label"])

    ddos_pred = cross_clf.predict(fri_ddos[cols])
    ddos_f1 = f1_score(fri_ddos["Binary_Label"], ddos_pred, average="macro", zero_division=0)
    ddos_rec = recall_score(fri_ddos["Binary_Label"], ddos_pred, zero_division=0)

    scan_pred = cross_clf.predict(fri_scan[cols])
    scan_f1 = f1_score(fri_scan["Binary_Label"], scan_pred, average="macro", zero_division=0)
    scan_rec = recall_score(fri_scan["Binary_Label"], scan_pred, zero_division=0)

    print(f"\n--- {setting_name} ({len(cols)} features) ---")
    print(f"Same-Day Binary     | Macro-F1: {bin_f1:.4f} | Attack Recall: {bin_rec:.4f}")
    print(f"Same-Day Multiclass | Macro-F1: {multi_f1:.4f}")
    print(f"Unseen Fri DDoS     | Macro-F1: {ddos_f1:.4f} | Attack Recall: {ddos_rec:.4f}")
    print(f"Unseen Fri PortScan | Macro-F1: {scan_f1:.4f} | Attack Recall: {scan_rec:.4f}")

    return [
        {"Setting": setting_name, "Evaluation": "Same-Day Binary", "Macro_F1": round(bin_f1, 4), "Attack_Recall": round(bin_rec, 4)},
        {"Setting": setting_name, "Evaluation": "Same-Day Multiclass", "Macro_F1": round(multi_f1, 4), "Attack_Recall": np.nan},
        {"Setting": setting_name, "Evaluation": "Unseen Fri DDoS", "Macro_F1": round(ddos_f1, 4), "Attack_Recall": round(ddos_rec, 4)},
        {"Setting": setting_name, "Evaluation": "Unseen Fri PortScan", "Macro_F1": round(scan_f1, 4), "Attack_Recall": round(scan_rec, 4)},
    ]


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    with open(MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)

    # 1. 5-Fold Cross-Validation
    run_cross_validation(df[feature_cols], df["Binary_Label"], df["Attack_Family"])

    # 2. Destination Port Ablation (motivated by SHAP #2 rank)
    print("\n" + "=" * 65)
    print("PART 2: DESTINATION PORT ABLATION STUDY")
    print("=" * 65)
    no_port_cols = [c for c in feature_cols if c != "Destination Port"]

    rows = []
    rows.extend(evaluate_port_setting(df, feature_cols, "With Destination Port"))
    rows.extend(evaluate_port_setting(df, no_port_cols, "Without Destination Port"))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "port_ablation_results.csv", index=False)

    # Plot comparison (Macro-F1)
    pivot_f1 = res_df.pivot(index="Evaluation", columns="Setting", values="Macro_F1")
    order = ["Same-Day Binary", "Same-Day Multiclass", "Unseen Fri DDoS", "Unseen Fri PortScan"]
    pivot_f1 = pivot_f1.reindex(order)

    ax = pivot_f1.plot(kind="bar", figsize=(9, 5), color=["#1c7ed6", "#f08c00"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Macro-F1 Score")
    ax.set_title("Effect of Removing 'Destination Port' (SHAP-Guided Ablation)")
    ax.set_xticklabels(order, rotation=15, ha="right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "port_ablation_comparison.png", dpi=150)
    plt.close()

    print(f"\nSaved results/port_ablation_results.csv and results/port_ablation_comparison.png")


if __name__ == "__main__":
    main()