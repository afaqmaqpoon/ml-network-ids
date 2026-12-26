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


def blend_toward(X_att: pd.DataFrame, cols: list[str], anchor: pd.Series, alpha: float) -> pd.DataFrame:
    X_mod = X_att.copy()
    for c in cols:
        if c in X_mod.columns:
            X_mod[c] = (1.0 - alpha) * X_mod[c] + alpha * anchor[c]
    return X_mod


def make_randomized_augmentations(
    X_att: pd.DataFrame,
    pool_cols: list[str],
    benign_med: pd.Series,
    benign_p25: pd.Series,
    rng: np.random.Generator,
) -> pd.DataFrame:
    n_aug = len(X_att) // 2
    idx = rng.choice(len(X_att), size=n_aug, replace=False)
    X_aug = X_att.iloc[idx].copy().reset_index(drop=True)

    # Vectorized per-row random subspace masking across pool_cols
    col_mat = X_aug[pool_cols].to_numpy(dtype=float)
    med_vec = benign_med[pool_cols].to_numpy(dtype=float)
    p25_vec = benign_p25[pool_cols].to_numpy(dtype=float)

    k = len(pool_cols)
    keep_prob = rng.uniform(0.25, 0.70, size=(n_aug, 1))
    mask = (rng.random(size=(n_aug, k)) < keep_prob).astype(float)
    alpha = rng.uniform(0.25, 1.00, size=(n_aug, 1))
    use_p25 = (rng.random(size=(n_aug, 1)) < 0.35).astype(float)
    target = (1.0 - use_p25) * med_vec + use_p25 * p25_vec

    blend = mask * alpha
    X_aug[pool_cols] = (1.0 - blend) * col_mat + blend * target
    return X_aug


def make_plot(df: pd.DataFrame, out_path: Path):
    labels = df["scenario"].tolist()
    x = np.arange(len(labels))
    w = 0.26

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - w, df["orig_recall"], w, label="Original HGB", color="#ef4444")
    ax.bar(x, df["v25_top5_recall"], w, label="Hardened v2.5 (Top-5)", color="#f59e0b")
    ax.bar(x + w, df["v38_subspace_recall"], w, label="Subspace v3.8 (Random)", color="#0ea5e9")

    ax.set_ylabel("Attack Recall (Higher = Better)")
    ax.set_title("Randomized-Subspace Adversarial Retraining (v3.8)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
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
    attack_train = X_train.iloc[np.where(y_train == 1)[0]]
    benign_med = benign_train.median()
    benign_p25 = benign_train.quantile(0.25)

    # Use top-20 highest variance features + SHAP_TOP_10 as a broad candidate pool
    top_var_cols = list(attack_train.std().sort_values(ascending=False).head(15).index)
    pool_cols = sorted(set(SHAP_TOP_10 + top_var_cols))

    print(f"Building randomized-subspace augmentations across {len(pool_cols)} features...")
    X_aug = make_randomized_augmentations(attack_train, pool_cols, benign_med, benign_p25, rng)
    y_aug = np.ones(len(X_aug), dtype=int)

    X_train_sub = pd.concat([X_train, X_aug], ignore_index=True)
    y_train_sub = np.concatenate([y_train, y_aug])

    print(f"Training Subspace Hardened HGB on {len(X_train_sub)} flows...")
    sub_model = HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    sub_model.fit(X_train_sub, y_train_sub)
    joblib.dump(sub_model, MODELS_DIR / "subspace_hardened_model.joblib")

    orig_model = joblib.load(MODELS_DIR / "best_binary_model.joblib")
    v25_model = joblib.load(MODELS_DIR / "hardened_binary_model.joblib")

    print("\nClean held-out test metrics (30,000 flows):")
    for label, mdl in [("Original HGB", orig_model), ("v2.5 Top-5 Hardened", v25_model), ("v3.8 Subspace Hardened", sub_model)]:
        pred = mdl.predict(X_test)
        f1 = f1_score(y_test, pred, average="macro")
        rec = recall_score(y_test, pred)
        tn = int(((y_test == 0) & (pred == 0)).sum())
        fp = int(((y_test == 0) & (pred == 1)).sum())
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        print(f"  {label:24s} -> Macro-F1={f1:.4f}, Recall={rec:.4f}, FPR={fpr:.4f}")

    X_att = X_test.iloc[np.where(y_test == 1)[0]].reset_index(drop=True)
    y_att = np.ones(len(X_att), dtype=int)

    scenarios = [
        ("Clean Attacks", X_att),
        ("Top-5 Median (a=1.00)", blend_toward(X_att, SHAP_TOP_5, benign_med, 1.00)),
        ("Ranks 6-10 (a=0.50)", blend_toward(X_att, SHAP_NEXT_5, benign_med, 0.50)),
        ("Ranks 6-10 (a=1.00)", blend_toward(X_att, SHAP_NEXT_5, benign_med, 1.00)),
        ("Top-5 p25 (a=0.75)", blend_toward(X_att, SHAP_TOP_5, benign_p25, 0.75)),
        ("Top-5 p25 (a=1.00)", blend_toward(X_att, SHAP_TOP_5, benign_p25, 1.00)),
        ("Top-10 Median (a=0.85)", blend_toward(X_att, SHAP_TOP_10, benign_med, 0.85)),
        ("Top-10 Median (a=1.00)", blend_toward(X_att, SHAP_TOP_10, benign_med, 1.00)),
    ]

    rows = []
    for name, X_s in scenarios:
        rows.append(
            {
                "scenario": name,
                "orig_recall": round(float(recall_score(y_att, orig_model.predict(X_s))), 4),
                "v25_top5_recall": round(float(recall_score(y_att, v25_model.predict(X_s))), 4),
                "v38_subspace_recall": round(float(recall_score(y_att, sub_model.predict(X_s))), 4),
            }
        )

    res_df = pd.DataFrame(rows)
    csv_out = RESULTS_DIR / "subspace_defense_results.csv"
    png_out = RESULTS_DIR / "subspace_defense_comparison.png"
    res_df.to_csv(csv_out, index=False)
    make_plot(res_df, png_out)

    print("\nAdversarial Recall Comparison:")
    print(res_df.to_string(index=False))
    print(f"\nSaved CSV: {csv_out}")
    print(f"Saved plot: {png_out}")


if __name__ == "__main__":
    main()