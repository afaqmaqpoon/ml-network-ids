import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

DATA_2017_PATH = Path("data/processed/cicids2017_subset.csv")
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


def load_2017(feature_cols: list[str]):
    df = pd.read_csv(DATA_2017_PATH)
    if "is_attack" in df.columns:
        y = df["is_attack"].astype(int).to_numpy()
    elif "Label_Binary" in df.columns:
        y = df["Label_Binary"].astype(int).to_numpy()
    else:
        y = (df["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(int).to_numpy()
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)


def load_2018_file(csv_path: Path, col_map: dict, feature_cols: list[str]):
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = df.columns.str.strip()
    df = df[df["Label"].astype(str).str.strip() != "Label"].copy()
    df = df.rename(columns=col_map)
    if "Fwd Header Length.1" not in df.columns and "Fwd Header Length" in df.columns:
        df["Fwd Header Length.1"] = df["Fwd Header Length"]

    y_all = (df["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(int)
    X_all = df[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = X_all.notna().all(axis=1)

    combined = X_all.loc[valid].copy()
    combined["_y"] = y_all.loc[valid].to_numpy()
    combined = combined.drop_duplicates()

    if len(combined) > MAX_ROWS_PER_FILE:
        combined, _ = train_test_split(
            combined, train_size=MAX_ROWS_PER_FILE, stratify=combined["_y"], random_state=RANDOM_STATE
        )
    return combined[feature_cols].reset_index(drop=True), combined["_y"].astype(int).to_numpy()


def metrics_from_preds(y_true: np.ndarray, preds: np.ndarray) -> dict:
    tn = int(((y_true == 0) & (preds == 0)).sum())
    fp = int(((y_true == 0) & (preds == 1)).sum())
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "actual_fpr": round(float(fpr), 4),
        "fpr_gap": round(abs(float(fpr) - TARGET_FPR), 4),
    }


def smooth_conformal_preds(s_cal_benign: np.ndarray, s_eval: np.ndarray, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """Smoothed split-conformal p-value: breaks exact score ties uniformly to guarantee ~alpha FPR."""
    sorted_cal = np.sort(s_cal_benign)
    n = len(sorted_cal)
    left = np.searchsorted(sorted_cal, s_eval, side="left")
    right = np.searchsorted(sorted_cal, s_eval, side="right")
    n_greater = n - right
    n_equal = right - left
    u = rng.uniform(0.0, 1.0, size=len(s_eval))
    p_vals = (n_greater + u * (n_equal + 1)) / (n + 1)
    return (p_vals <= alpha).astype(int)


def make_plot(res_df: pd.DataFrame, out_path: Path):
    datasets = ["02-16-2018", "02-21-2018"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=False)

    for ax, ds in zip(axes, datasets):
        sub = res_df[res_df["dataset"] == ds]
        labels = [f"{m}\n({mo.split()[0]})" for mo, m in zip(sub["model"], sub["method"])]
        x = np.arange(len(labels))
        w = 0.36

        ax.bar(x - w / 2, sub["actual_fpr"], w, label="Actual FPR (target 0.01)", color="#ef4444")
        ax.bar(x + w / 2, sub["recall"], w, label="Attack Recall", color="#0ea5e9")
        ax.axhline(TARGET_FPR, color="#111827", linestyle="--", linewidth=1.2, label="Target FPR = 1%")

        ax.set_title(f"{ds} (Label-Free Benign-Only Calibration)", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        if ds == "02-16-2018":
            ax.set_ylabel("Rate")
        else:
            ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Tie-Aware Label-Free Domain Adaptation at 1% Target FPR (v4.0)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    rng = np.random.default_rng(RANDOM_STATE)
    feature_cols = json.loads((MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    col_map = load_col_map(Path("src/cross_dataset_eval.py"))

    X_train, _, y_train, _ = load_2017(feature_cols)

    print("Training HGB (trees) and MLP (continuous neural) on CICIDS2017...")
    hgb = HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    hgb.fit(X_train, y_train)

    mlp = Pipeline([
        ("scaler", RobustScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, random_state=RANDOM_STATE)),
    ])
    mlp.fit(X_train, y_train)

    rows = []
    for ds_name, fname in [("02-16-2018", "02-16-2018.csv"), ("02-21-2018", "02-21-2018.csv")]:
        X_18, y_18 = load_2018_file(RAW_2018_DIR / fname, col_map, feature_cols)
        X_cal, X_eval, y_cal, y_eval = train_test_split(
            X_18, y_18, train_size=0.30, stratify=y_18, random_state=RANDOM_STATE
        )
        cal_b_mask = y_cal == 0

        # HGB probabilities and raw log-odds
        p_cal_h = hgb.predict_proba(X_cal)[:, 1][cal_b_mask]
        p_eval_h = hgb.predict_proba(X_eval)[:, 1]
        z_cal_h = hgb.decision_function(X_cal)[cal_b_mask]
        z_eval_h = hgb.decision_function(X_eval)

        tie_rate = 1.0 - (len(np.unique(p_cal_h)) / len(p_cal_h))
        auc_h = roc_auc_score(y_eval, p_eval_h)
        print(f"\n[{ds_name}] HGB AUC={auc_h:.4f}, benign prob tie-fraction={tie_rate:.3f}")

        t_p = float(np.quantile(p_cal_h, 1.0 - TARGET_FPR))
        t_z = float(np.quantile(z_cal_h, 1.0 - TARGET_FPR))

        for method, preds in [
            ("Naive >= q99", (p_eval_h >= t_p).astype(int)),
            ("Strict > q99", (p_eval_h > t_p).astype(int)),
            ("Logit > q99", (z_eval_h > t_z).astype(int)),
            ("Conformal Smooth", smooth_conformal_preds(z_cal_h, z_eval_h, TARGET_FPR, rng)),
        ]:
            m = metrics_from_preds(y_eval, preds)
            rows.append({"dataset": ds_name, "model": "HGB", "method": method, "roc_auc": round(float(auc_h), 4), **m})

        # MLP continuous probabilities
        p_cal_m = mlp.predict_proba(X_cal)[:, 1][cal_b_mask]
        p_eval_m = mlp.predict_proba(X_eval)[:, 1]
        auc_m = roc_auc_score(y_eval, p_eval_m)
        t_pm = float(np.quantile(p_cal_m, 1.0 - TARGET_FPR))
        print(f"[{ds_name}] MLP AUC={auc_m:.4f}, benign unique scores={len(np.unique(p_cal_m))}/{len(p_cal_m)}")

        for method, preds in [
            ("Naive >= q99", (p_eval_m >= t_pm).astype(int)),
            ("Conformal Smooth", smooth_conformal_preds(p_cal_m, p_eval_m, TARGET_FPR, rng)),
        ]:
            m = metrics_from_preds(y_eval, preds)
            rows.append({"dataset": ds_name, "model": "MLP", "method": method, "roc_auc": round(float(auc_m), 4), **m})

    res_df = pd.DataFrame(rows)
    csv_out = RESULTS_DIR / "tie_aware_adaptation.csv"
    png_out = RESULTS_DIR / "tie_aware_adaptation.png"
    res_df.to_csv(csv_out, index=False)
    make_plot(res_df, png_out)

    print("\nLabel-Free Benign-Only Adaptation Results (Target FPR = 0.0100):")
    print(res_df.to_string(index=False))
    print(f"\nSaved CSV: {csv_out}")
    print(f"Saved plot: {png_out}")


if __name__ == "__main__":
    main()