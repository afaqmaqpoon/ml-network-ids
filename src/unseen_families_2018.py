import ast
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

RAW_2018_DIR = Path("data/raw_2018")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
MAX_ROWS_PER_FILE = 60_000
TARGET_FPR = 0.01


def load_col_map(source_path: Path) -> dict:
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "COL_MAP_2018_TO_2017":
                    return ast.literal_eval(node.value)
    raise ValueError("COL_MAP_2018_TO_2017 not found in src/cross_dataset_eval.py")


def load_2018_file(csv_path: Path, col_map: dict, feature_cols: list[str]):
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = df.columns.str.strip()
    df = df[df["Label"].astype(str).str.strip() != "Label"].copy()
    raw_labels = df["Label"].astype(str).str.strip()
    df = df.rename(columns=col_map)
    if "Fwd Header Length.1" not in df.columns and "Fwd Header Length" in df.columns:
        df["Fwd Header Length.1"] = df["Fwd Header Length"]

    X_all = df[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = X_all.notna().all(axis=1)

    combined = X_all.loc[valid].copy()
    combined["_raw"] = raw_labels.loc[valid].to_numpy()
    combined["_y"] = (combined["_raw"].str.upper() != "BENIGN").astype(int)
    combined = combined.drop_duplicates()

    print(f"\nLoaded {csv_path.name} ({len(combined)} unique valid rows):")
    print(combined["_raw"].value_counts().to_string())

    if len(combined) > MAX_ROWS_PER_FILE:
        combined, _ = train_test_split(
            combined, train_size=MAX_ROWS_PER_FILE, stratify=combined["_y"], random_state=RANDOM_STATE
        )
    return (
        combined[feature_cols].reset_index(drop=True),
        combined["_y"].astype(int).to_numpy(),
        combined["_raw"].to_numpy(),
    )


def smooth_conformal_preds(s_cal_benign: np.ndarray, s_eval: np.ndarray, alpha: float, rng: np.random.Generator) -> np.ndarray:
    sorted_cal = np.sort(s_cal_benign)
    n = len(sorted_cal)
    left = np.searchsorted(sorted_cal, s_eval, side="left")
    right = np.searchsorted(sorted_cal, s_eval, side="right")
    u = rng.uniform(0.0, 1.0, size=len(s_eval))
    p_vals = ((n - right) + u * (right - left + 1)) / (n + 1)
    return (p_vals <= alpha).astype(int)


def eval_preds(y_true: np.ndarray, preds: np.ndarray) -> dict:
    tn = int(((y_true == 0) & (preds == 0)).sum())
    fp = int(((y_true == 0) & (preds == 1)).sum())
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "actual_fpr": round(float(fpr), 4),
    }


def make_plot(res_df: pd.DataFrame, out_path: Path):
    datasets = res_df["dataset"].unique().tolist()
    fig, axes = plt.subplots(1, len(datasets), figsize=(12, 5), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        sub = res_df[res_df["dataset"] == ds]
        labels = [f"{m.split()[0]}\n{me}" for m, me in zip(sub["model"], sub["method"])]
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, sub["recall"], w, label="Attack Recall", color="#0ea5e9")
        ax.bar(x + w / 2, sub["macro_f1"], w, label="Macro-F1", color="#10b981")
        auc_h = sub[sub["model"] == "HGB v1.0"]["roc_auc"].iloc[0]
        ax.set_title(f"{ds}\n(HGB Zero-Shot ROC-AUC = {auc_h:.4f})", fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=7.5)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if ds == datasets[0]:
            ax.set_ylabel("Score")
        else:
            ax.legend(fontsize=8)

    fig.suptitle("Zero-Shot Transfer to Unseen 2018 Attack Families (v4.1)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    rng = np.random.default_rng(RANDOM_STATE)
    feature_cols = json.loads((MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    col_map = load_col_map(Path("src/cross_dataset_eval.py"))

    models = [
        ("HGB v1.0", joblib.load(MODELS_DIR / "best_binary_model.joblib")),
        ("Subspace v3.8", joblib.load(MODELS_DIR / "subspace_hardened_model.joblib")),
    ]

    datasets = [
        ("02-14-2018 (BruteForce)", RAW_2018_DIR / "02-14-2018.csv"),
        ("03-02-2018 (Botnet)", RAW_2018_DIR / "03-02-2018.csv"),
    ]

    rows = []
    for ds_label, path in datasets:
        if not path.exists():
            print(f"Skipping missing file: {path}")
            continue
        X_18, y_18, _ = load_2018_file(path, col_map, feature_cols)
        X_cal, X_eval, y_cal, y_eval = train_test_split(
            X_18, y_18, train_size=0.30, stratify=y_18, random_state=RANDOM_STATE
        )
        cal_b = y_cal == 0

        for m_label, mdl in models:
            p_cal_b = mdl.predict_proba(X_cal)[:, 1][cal_b]
            p_eval = mdl.predict_proba(X_eval)[:, 1]
            z_cal_b = mdl.decision_function(X_cal)[cal_b]
            z_eval = mdl.decision_function(X_eval)
            auc = float(roc_auc_score(y_eval, p_eval))
            t_z = float(np.quantile(z_cal_b, 1.0 - TARGET_FPR))

            for meth, preds in [
                ("Default 0.50", (p_eval >= 0.50).astype(int)),
                ("Strict > q99", (z_eval > t_z).astype(int)),
                ("Conformal", smooth_conformal_preds(z_cal_b, z_eval, TARGET_FPR, rng)),
            ]:
                rows.append({
                    "dataset": ds_label,
                    "model": m_label,
                    "method": meth,
                    "roc_auc": round(auc, 4),
                    **eval_preds(y_eval, preds),
                })

    res_df = pd.DataFrame(rows)
    csv_out = RESULTS_DIR / "unseen_families_2018.csv"
    png_out = RESULTS_DIR / "unseen_families_2018.png"
    res_df.to_csv(csv_out, index=False)
    make_plot(res_df, png_out)

    print("\nUnseen Attack Families Results (70% held-out 2018 split):")
    print(res_df.to_string(index=False))
    print(f"\nSaved CSV: {csv_out}")
    print(f"Saved plot: {png_out}")


if __name__ == "__main__":
    main()