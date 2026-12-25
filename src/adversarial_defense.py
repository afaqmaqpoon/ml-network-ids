import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/processed/cicids2017_subset.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
ALPHAS = [0.0, 0.25, 0.50, 0.75, 1.00]
TRAIN_AUG_FRACTION = 0.50  # Augment 50% of training attacks with mimicry blends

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
    alpha: float | np.ndarray,
) -> pd.DataFrame:
    X_adv = X_attacks.copy()
    for col in cols:
        if col in X_adv.columns:
            med = float(benign_medians[col])
            X_adv[col] = (1.0 - alpha) * X_adv[col].values + alpha * med
    return X_adv


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    with open(MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)

    X = df[feature_cols]
    y_bin = df["Binary_Label"]
    families = df["Attack_Family"]

    # Match exact holdout split from train_models.py (zero leakage)
    X_train, X_test, y_train, y_test, _, fam_test = train_test_split(
        X, y_bin, families, test_size=0.20, stratify=y_bin, random_state=RANDOM_STATE
    )

    benign_medians = X_train[y_train == 0].median()

    # Build adversarially augmented training set (strictly inside X_train)
    rng = np.random.default_rng(RANDOM_STATE)
    train_attacks = X_train[y_train == 1]
    n_aug = int(len(train_attacks) * TRAIN_AUG_FRACTION)
    aug_sample = train_attacks.sample(n=n_aug, random_state=RANDOM_STATE)
    rand_alphas = rng.choice([0.25, 0.50, 0.75, 1.00], size=n_aug)
    X_aug_attacks = mimicry_blend(
        aug_sample, benign_medians, TOP_BEHAVIORAL_FEATURES, rand_alphas
    )
    y_aug_attacks = pd.Series(np.ones(n_aug, dtype=int))

    X_train_hard = pd.concat([X_train, X_aug_attacks], ignore_index=True)
    y_train_hard = pd.concat([y_train.reset_index(drop=True), y_aug_attacks], ignore_index=True)

    print(
        f"Training hardened HistGradientBoosting on {len(X_train_hard):,} flows "
        f"(+{n_aug:,} mimicry-augmented training attacks)..."
    )
    orig_model = joblib.load(MODELS_DIR / "best_binary_model.joblib")
    hard_model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.1,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    hard_model.fit(X_train_hard, y_train_hard)
    joblib.dump(hard_model, MODELS_DIR / "hardened_binary_model.joblib")

    # 1. Clean test set comparison (including Benign FPR trade-off)
    print("\n=== Clean Held-Out Test Set (30,000 flows) ===")
    benign_mask = (y_test == 0).values
    clean_rows = []
    for label, model in [("Original", orig_model), ("Hardened", hard_model)]:
        preds = model.predict(X_test)
        f1 = f1_score(y_test, preds, average="macro")
        rec = recall_score(y_test, preds, zero_division=0)
        fpr = float((preds[benign_mask] == 1).mean())
        print(f"  {label:10s} | Macro-F1: {f1:.4f} | Attack Recall: {rec:.4f} | Benign FPR: {fpr:.4f}")
        clean_rows.append(
            {
                "Model": label,
                "Blend_Pct": -1,
                "Eval_Type": "Clean_Full_Test",
                "Macro_F1": round(float(f1), 4),
                "Attack_Recall": round(float(rec), 4),
                "Benign_FPR": round(fpr, 4),
                "DoS_Recall": np.nan,
                "DDoS_Recall": np.nan,
                "PortScan_Recall": np.nan,
            }
        )

    # 2. Mimicry attack comparison on held-out ATTACK flows
    attack_mask = (y_test == 1).values
    X_attacks = X_test.iloc[attack_mask].copy()
    y_attacks = y_test.iloc[attack_mask].values
    fam_attacks = fam_test.iloc[attack_mask].values

    rows = list(clean_rows)
    for label, model in [("Original", orig_model), ("Hardened", hard_model)]:
        print(f"\n=== Mimicry Recall: {label} Model ({len(X_attacks):,} attack flows) ===")
        for alpha in ALPHAS:
            X_adv = (
                X_attacks.copy()
                if alpha == 0.0
                else mimicry_blend(X_attacks, benign_medians, TOP_BEHAVIORAL_FEATURES, alpha)
            )
            preds = model.predict(X_adv)
            rec = recall_score(y_attacks, preds, zero_division=0)

            fam_rec = {}
            fam_parts = []
            for fam in ["DoS", "DDoS", "PortScan"]:
                mask = fam_attacks == fam
                val = float(preds[mask].mean()) if mask.any() else np.nan
                fam_rec[fam] = round(val, 4)
                fam_parts.append(f"{fam}: {val*100:.1f}%")

            print(
                f"  alpha={int(alpha*100):3d}% | Recall: {rec*100:5.1f}% | " + " | ".join(fam_parts)
            )
            rows.append(
                {
                    "Model": label,
                    "Blend_Pct": int(alpha * 100),
                    "Eval_Type": "Mimicry_Attack",
                    "Macro_F1": np.nan,
                    "Attack_Recall": round(float(rec), 4),
                    "Benign_FPR": np.nan,
                    "DoS_Recall": fam_rec["DoS"],
                    "DDoS_Recall": fam_rec["DDoS"],
                    "PortScan_Recall": fam_rec["PortScan"],
                }
            )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "adversarial_defense_results.csv", index=False)

    # Plot Original vs. Hardened recall curve
    mim_df = res_df[res_df["Eval_Type"] == "Mimicry_Attack"]
    plt.figure(figsize=(8, 5))
    colors = {"Original": "#c92a2a", "Hardened": "#2b8a3e"}
    for label in ["Original", "Hardened"]:
        sub = mim_df[mim_df["Model"] == label]
        plt.plot(
            sub["Blend_Pct"],
            sub["Attack_Recall"] * 100,
            marker="o",
            linewidth=2,
            color=colors[label],
            label=f"{label} HistGradientBoosting",
        )

    plt.ylim(0, 105)
    plt.xticks([int(a * 100) for a in ALPHAS])
    plt.xlabel("Mimicry Blend Toward BENIGN Median (%)")
    plt.ylabel("Attack Detection Rate / Recall (%)")
    plt.title("Adversarial Retraining Defense: Original vs. Hardened Model")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "adversarial_defense_comparison.png", dpi=150)
    plt.close()

    print("\nSaved results/adversarial_defense_results.csv and results/adversarial_defense_comparison.png")


if __name__ == "__main__":
    main()