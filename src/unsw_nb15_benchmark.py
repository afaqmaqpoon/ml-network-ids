from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

UNSW_DIR = Path("data/unsw_nb15")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42


def load_unsw(train_path: Path, test_path: Path):
    tr = pd.read_csv(train_path)
    te = pd.read_csv(test_path)
    drop_cols = [c for c in ("id", "label", "attack_cat") if c in tr.columns]

    y_tr = tr["label"].astype(int).to_numpy()
    y_te = te["label"].astype(int).to_numpy()
    cat_te = te["attack_cat"].astype(str).str.strip().to_numpy() if "attack_cat" in te.columns else None

    X_tr = tr.drop(columns=drop_cols, errors="ignore").copy()
    X_te = te.drop(columns=drop_cols, errors="ignore").copy()

    cat_cols = [c for c in X_tr.columns if X_tr[c].dtype == "object"]
    num_cols = [c for c in X_tr.columns if c not in cat_cols]

    for c in num_cols:
        X_tr[c] = pd.to_numeric(X_tr[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X_te[c] = pd.to_numeric(X_te[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype(str).str.strip()
        X_te[c] = X_te[c].astype(str).str.strip()

    print(f"Loaded UNSW-NB15: train={len(X_tr)}, test={len(X_te)}, num={len(num_cols)}, cat={len(cat_cols)}")
    return X_tr, X_te, y_tr, y_te, cat_te, num_cols, cat_cols


def make_plot(res_df: pd.DataFrame, fam_df: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    x = np.arange(len(res_df))
    w = 0.25
    axes[0].bar(x - w, res_df["macro_f1"], w, label="Macro-F1", color="#0ea5e9")
    axes[0].bar(x, res_df["recall"], w, label="Attack Recall", color="#10b981")
    axes[0].bar(x + w, res_df["roc_auc"], w, label="ROC-AUC", color="#6366f1")
    axes[0].set_title("UNSW-NB15 Binary Benchmark (Argus/Zeek)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(res_df["model"])
    axes[0].set_ylim(0, 1.08)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    if len(fam_df):
        f_sorted = fam_df.sort_values("hgb_recall", ascending=True)
        axes[1].barh(f_sorted["attack_cat"], f_sorted["hgb_recall"], color="#f59e0b")
        axes[1].set_title("HGB Recall by UNSW-NB15 Attack Family")
        axes[1].set_xlim(0, 1.08)
        axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("Cross-Toolchain Benchmark: UNSW-NB15 (v4.6)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    train_path = UNSW_DIR / "UNSW_NB15_training-set.csv"
    test_path = UNSW_DIR / "UNSW_NB15_testing-set.csv"
    if not (train_path.exists() and test_path.exists()):
        print(f"Missing UNSW-NB15 CSVs in {UNSW_DIR}. Download from https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15")
        return

    X_tr, X_te, y_tr, y_te, cat_te, num_cols, cat_cols = load_unsw(train_path, test_path)

    pre = ColumnTransformer([
        ("num", RobustScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])

    models = [
        ("HGB", HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
        ("RandomForest", RandomForestClassifier(n_estimators=150, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE)),
        ("MLP (64-32)", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60, early_stopping=True, random_state=RANDOM_STATE)),
    ]

    rows = []
    hgb_preds = None
    for name, est in models:
        print(f"Training {name} on UNSW-NB15...")
        pipe = Pipeline([("pre", pre), ("clf", est)])
        pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)[:, 1]
        preds = (probs >= 0.5).astype(int)
        if name == "HGB":
            hgb_preds = preds
        tn = int(((y_te == 0) & (preds == 0)).sum())
        fp = int(((y_te == 0) & (preds == 1)).sum())
        rows.append({
            "model": name,
            "roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
            "macro_f1": round(float(f1_score(y_te, preds, average="macro")), 4),
            "recall": round(float(recall_score(y_te, preds)), 4),
            "precision": round(float(precision_score(y_te, preds)), 4),
            "fpr": round(float(fp / (fp + tn)), 4),
        })

    fam_rows = []
    if cat_te is not None and hgb_preds is not None:
        for fam in sorted(set(cat_te)):
            if fam.lower() == "normal":
                continue
            mask = cat_te == fam
            if mask.sum() > 0:
                fam_rows.append({
                    "attack_cat": fam,
                    "count": int(mask.sum()),
                    "hgb_recall": round(float(hgb_preds[mask].mean()), 4),
                })

    res_df = pd.DataFrame(rows)
    fam_df = pd.DataFrame(fam_rows)
    res_df.to_csv(RESULTS_DIR / "unsw_nb15_results.csv", index=False)
    fam_df.to_csv(RESULTS_DIR / "unsw_nb15_per_family.csv", index=False)
    make_plot(res_df, fam_df, RESULTS_DIR / "unsw_nb15_benchmark.png")

    print("\nUNSW-NB15 Official Train/Test Split Results (v4.6):")
    print(res_df.to_string(index=False))
    if len(fam_df):
        print("\nHGB Per-Family Recall:")
        print(fam_df.sort_values("hgb_recall", ascending=False).to_string(index=False))
    print("\nSaved results/unsw_nb15_results.csv, results/unsw_nb15_per_family.csv, results/unsw_nb15_benchmark.png")


if __name__ == "__main__":
    main()