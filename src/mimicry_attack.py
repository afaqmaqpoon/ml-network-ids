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
ALPHAS = [0.0, 0.25, 0.50, 0.75, 1.00]

# Top SHAP behavioral features (from src/shap_explain.py)
TOP_BEHAVIORAL_FEATURES = [
    "Bwd Packet Length Std",
    "Average Packet Size",
    "Total Length of Bwd Packets",
    "Init_Win_bytes_backward",
    "Init_Win_bytes_forward",
]


def mimicry_blend(
    X_attacks: pd.DataFrame,
    benign_medians: pd.Series,
    cols: list[str],
    alpha: float,
    spoof_port: bool = False,
) -> pd.DataFrame:
    X_adv = X_attacks.copy()
    if alpha == 0.0:
        return X_adv

    for col in cols:
        if col in X_adv.columns:
            X_adv[col] = (1.0 - alpha) * X_adv[col] + alpha * float(benign_medians[col])

    # Optionally mimic a common benign HTTPS/HTTP port at high mimicry levels
    if spoof_port and "Destination Port" in X_adv.columns:
        X_adv["Destination Port"] = float(benign_medians["Destination Port"])

    return X_adv


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    with open(MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)

    X = df[feature_cols]
    y_bin = df["Binary_Label"]
    families = df["Attack_Family"]

    # Match exact holdout split from train_models.py (zero leakage: medians from X_train only)
    X_train, X_test, y_train, y_test, _, fam_test = train_test_split(
        X, y_bin, families, test_size=0.20, stratify=y_bin, random_state=RANDOM_STATE
    )

    benign_medians = X_train[y_train == 0].median()

    attack_mask = (y_test == 1).values
    X_attacks = X_test.iloc[attack_mask].copy()
    y_attacks = y_test.iloc[attack_mask].values
    fam_attacks = fam_test.iloc[attack_mask].values

    model = joblib.load(MODELS_DIR / "best_binary_model.joblib")
    print(f"Testing SHAP-guided mimicry on {len(X_attacks):,} held-out ATTACK flows.")
    print(f"Benign median Destination Port (from train set): {benign_medians['Destination Port']:.0f}")

    configs = [
        ("Top-5 SHAP Behavioral Only", TOP_BEHAVIORAL_FEATURES, False),
        ("Top-5 SHAP + Spoofed Benign Port", TOP_BEHAVIORAL_FEATURES, True),
    ]

    rows = []
    for name, cols, spoof_port in configs:
        print(f"\n=== {name} ===")
        for alpha in ALPHAS:
            X_adv = mimicry_blend(X_attacks, benign_medians, cols, alpha, spoof_port=spoof_port)
            preds = model.predict(X_adv)
            rec = recall_score(y_attacks, preds, zero_division=0)
            evasion = 1.0 - rec

            row = {
                "Config": name,
                "Blend_Pct": int(alpha * 100),
                "Attack_Recall": round(float(rec), 4),
                "Evasion_Rate": round(float(evasion), 4),
            }

            fam_parts = []
            for fam in ["DoS", "DDoS", "PortScan"]:
                mask = fam_attacks == fam
                f_rec = float(preds[mask].mean()) if mask.any() else np.nan
                row[f"{fam}_Recall"] = round(f_rec, 4)
                fam_parts.append(f"{fam}: {f_rec*100:.1f}%")

            print(
                f"  alpha={int(alpha*100):3d}% | Recall: {rec*100:5.1f}% "
                f"| Evasion: {evasion*100:5.1f}% | " + " | ".join(fam_parts)
            )
            rows.append(row)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "mimicry_attack_results.csv", index=False)

    plt.figure(figsize=(8, 5))
    colors = {
        "Top-5 SHAP Behavioral Only": "#1c7ed6",
        "Top-5 SHAP + Spoofed Benign Port": "#c92a2a",
    }
    for name, _, _ in configs:
        sub = res_df[res_df["Config"] == name]
        plt.plot(
            sub["Blend_Pct"],
            sub["Attack_Recall"] * 100,
            marker="o",
            linewidth=2,
            color=colors[name],
            label=name,
        )

    plt.ylim(0, 105)
    plt.xticks([int(a * 100) for a in ALPHAS])
    plt.xlabel("Mimicry Blend Toward BENIGN Median (%)")
    plt.ylabel("Attack Detection Rate / Recall (%)")
    plt.title("SHAP-Guided Mimicry Attack (Best Binary Model)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "mimicry_attack_curve.png", dpi=150)
    plt.close()

    print("\nSaved results/mimicry_attack_results.csv and results/mimicry_attack_curve.png")


if __name__ == "__main__":
    main()