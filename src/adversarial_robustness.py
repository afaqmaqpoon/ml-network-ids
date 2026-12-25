import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/processed/cicids2017_subset.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
EPSILONS = [0.0, 0.10, 0.25, 0.50, 1.00]

# Domain-modifiable feature groups (checked defensively against feature_cols)
DELAY_INCREASE_COLS = [
    "Flow Duration",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
]

RATE_DECREASE_COLS = [
    "Flow Bytes/s",
    "Flow Packets/s",
    "Fwd Packets/s",
    "Bwd Packets/s",
]

PADDING_INCREASE_COLS = [
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Max",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Packet Length Mean",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Subflow Fwd Bytes",
    "Subflow Bwd Bytes",
]


def apply_perturbation(
    X_attacks: pd.DataFrame, strategy: str, eps: float
) -> pd.DataFrame:
    if eps == 0.0:
        return X_attacks.copy()

    X_adv = X_attacks.copy()
    factor = 1.0 + eps

    if strategy in ("Timing Delay", "Combined (Delay + Padding)"):
        for col in DELAY_INCREASE_COLS:
            if col in X_adv.columns:
                X_adv[col] = X_adv[col] * factor
        for col in RATE_DECREASE_COLS:
            if col in X_adv.columns:
                X_adv[col] = X_adv[col] / factor

    if strategy in ("Packet Padding", "Combined (Delay + Padding)"):
        for col in PADDING_INCREASE_COLS:
            if col in X_adv.columns:
                X_adv[col] = X_adv[col] * factor

    return X_adv


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    with open(MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)

    X = df[feature_cols]
    y_bin = df["Binary_Label"]
    families = df["Attack_Family"]

    # Match the exact stratified holdout split used in train_models.py
    _, X_test, _, y_test, _, fam_test = train_test_split(
        X, y_bin, families, test_size=0.20, stratify=y_bin, random_state=RANDOM_STATE
    )

    attack_mask = (y_test == 1).values
    X_attacks = X_test.iloc[attack_mask].copy()
    y_attacks = y_test.iloc[attack_mask].values
    fam_attacks = fam_test.iloc[attack_mask].values

    model = joblib.load(MODELS_DIR / "best_binary_model.joblib")
    print(f"Loaded best binary model. Testing on {len(X_attacks):,} held-out ATTACK flows.")

    strategies = ["Timing Delay", "Packet Padding", "Combined (Delay + Padding)"]
    rows = []

    for strategy in strategies:
        print(f"\n=== Strategy: {strategy} ===")
        for eps in EPSILONS:
            X_adv = apply_perturbation(X_attacks, strategy, eps)
            preds = model.predict(X_adv)
            overall_rec = recall_score(y_attacks, preds, zero_division=0)
            evasion_rate = 1.0 - overall_rec

            row = {
                "Strategy": strategy,
                "Perturbation_Pct": int(eps * 100),
                "Attack_Recall": round(float(overall_rec), 4),
                "Evasion_Rate": round(float(evasion_rate), 4),
            }

            fam_parts = []
            for fam in ["DoS", "DDoS", "PortScan"]:
                mask = fam_attacks == fam
                f_rec = float(preds[mask].mean()) if mask.any() else np.nan
                row[f"{fam}_Recall"] = round(f_rec, 4)
                fam_parts.append(f"{fam}: {f_rec*100:.1f}%")

            print(
                f"  +{int(eps*100):3d}% | Recall: {overall_rec*100:5.1f}% "
                f"| Evasion: {evasion_rate*100:5.1f}% | " + " | ".join(fam_parts)
            )
            rows.append(row)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "adversarial_robustness.csv", index=False)

    # Plot Recall vs. Perturbation Strength
    plt.figure(figsize=(8, 5))
    colors = {
        "Timing Delay": "#1c7ed6",
        "Packet Padding": "#f08c00",
        "Combined (Delay + Padding)": "#c92a2a",
    }
    for strategy in strategies:
        sub = res_df[res_df["Strategy"] == strategy]
        plt.plot(
            sub["Perturbation_Pct"],
            sub["Attack_Recall"] * 100,
            marker="o",
            linewidth=2,
            color=colors[strategy],
            label=strategy,
        )

    plt.ylim(0, 105)
    plt.xticks([int(e * 100) for e in EPSILONS])
    plt.xlabel("Feature Perturbation Strength (%)")
    plt.ylabel("Attack Detection Rate / Recall (%)")
    plt.title("Adversarial Evasion Stress Test (Best Binary Model)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "adversarial_robustness.png", dpi=150)
    plt.close()

    print("\nSaved results/adversarial_robustness.csv and results/adversarial_robustness.png")


if __name__ == "__main__":
    main()