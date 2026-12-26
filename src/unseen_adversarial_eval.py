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

SHAP_TOP_5 = [
    "Bwd Packet Length Std",
    "Destination Port",
    "Average Packet Size",
    "Total Length of Bwd Packets",
    "Init_Win_bytes_backward",
]

SHAP_NEXT_5 = [
    "Init_Win_bytes_forward",
    "PSH Flag Count",
    "Bwd Packet Length Mean",
    "Bwd Packets/s",
    "Bwd Header Length",
]

SHAP_TOP_10 = SHAP_TOP_5 + SHAP_NEXT_5


def load_split(feature_cols: list[str]):
    df = pd.read_csv(DATA_PATH)
    if "is_attack" in df.columns:
        y = df["is_attack"].astype(int).to_numpy()
    elif "Label_Binary" in df.columns:
        y = df["Label_Binary"].astype(int).to_numpy()
    else:
        y = (df["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(int).to_numpy()

    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)


def blend_toward(X_attack: pd.DataFrame, cols: list[str], anchors: pd.Series, alpha: float) -> pd.DataFrame:
    X_mod = X_attack.copy()
    for c in cols:
        if c in X_mod.columns:
            X_mod[c] = (1.0 - alpha) * X_mod[c] + alpha * anchors[c]
    return X_mod


def apply_random_jitter(X_attack: pd.DataFrame, low: float, high: float, rng: np.random.Generator) -> pd.DataFrame:
    X_mod = X_attack.copy()
    target_cols = [
        c for c in X_mod.columns
        if any(k in c for k in ("Duration", "IAT", "Packet Length", "Segment Size", "Total Length"))
    ]
    for c in target_cols:
        scale = rng.uniform(low, high, size=len(X_mod))
        X_mod[c] = X_mod[c] * scale
    return X_mod


def make_plot(df: pd.DataFrame, out_path: Path):
    labels = df["scenario"].tolist()
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 6))
    b1 = ax.bar(x - width / 2, df["orig_recall"], width, label="Original HGB", color="#ef4444")
    b2 = ax.bar(x + width / 2, df["hard_recall"], width, label="Hardened HGB (v2.5)", color="#2563eb")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("Attack Recall (Higher = Better)")
    ax.set_title("Unseen-Strategy Adversarial Evaluation: Original vs. Hardened HGB", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    rng = np.random.default_rng(RANDOM_STATE)
    feature_cols = json.loads((MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))

    X_train, X_test, y_train, y_test = load_split(feature_cols)
    benign_train = X_train.iloc[np.where(y_train == 0)[0]]
    benign_med = benign_train.median()
    benign_p25 = benign_train.quantile(0.25)

    attack_idx = np.where(y_test == 1)[0]
    X_att = X_test.iloc[attack_idx].reset_index(drop=True)
    y_att = np.ones(len(X_att), dtype=int)

    orig_model = joblib.load(MODELS_DIR / "best_binary_model.joblib")
    hard_model = joblib.load(MODELS_DIR / "hardened_binary_model.joblib")

    print(f"Loaded {len(X_att)} held-out test attacks for unseen-strategy evaluation.")

    scenarios = [
        ("Clean (Unmodified)", X_att),
        ("Seen: Top-5 Median (a=1.00)", blend_toward(X_att, SHAP_TOP_5, benign_med, 1.00)),
        ("Unseen: Ranks 6-10 (a=0.50)", blend_toward(X_att, SHAP_NEXT_5, benign_med, 0.50)),
        ("Unseen: Ranks 6-10 (a=1.00)", blend_toward(X_att, SHAP_NEXT_5, benign_med, 1.00)),
        ("Unseen: Top-5 p25 (a=0.75)", blend_toward(X_att, SHAP_TOP_5, benign_p25, 0.75)),
        ("Unseen: Top-5 p25 (a=1.00)", blend_toward(X_att, SHAP_TOP_5, benign_p25, 1.00)),
        ("Unseen: Jitter 2x-4x", apply_random_jitter(X_att, 2.0, 4.0, rng)),
        ("Unseen: Top-10 Median (a=0.50)", blend_toward(X_att, SHAP_TOP_10, benign_med, 0.50)),
        ("Unseen: Top-10 Median (a=0.85)", blend_toward(X_att, SHAP_TOP_10, benign_med, 0.85)),
        ("Unseen: Top-10 Median (a=1.00)", blend_toward(X_att, SHAP_TOP_10, benign_med, 1.00)),
    ]

    rows = []
    for name, X_scen in scenarios:
        orig_pred = orig_model.predict(X_scen)
        hard_pred = hard_model.predict(X_scen)
        orig_rec = float(recall_score(y_att, orig_pred))
        hard_rec = float(recall_score(y_att, hard_pred))
        rows.append(
            {
                "scenario": name,
                "orig_recall": round(orig_rec, 4),
                "hard_recall": round(hard_rec, 4),
                "delta": round(hard_rec - orig_rec, 4),
            }
        )

    res_df = pd.DataFrame(rows)
    csv_out = RESULTS_DIR / "unseen_adversarial_results.csv"
    png_out = RESULTS_DIR / "unseen_adversarial_comparison.png"
    res_df.to_csv(csv_out, index=False)
    make_plot(res_df, png_out)

    print("\nAttack Recall (Original HGB vs. Hardened HGB):")
    print(res_df.to_string(index=False))
    print(f"\nSaved CSV: {csv_out}")
    print(f"Saved plot: {png_out}")


if __name__ == "__main__":
    main()