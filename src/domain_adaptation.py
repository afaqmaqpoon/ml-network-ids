import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

DATA_2017_PATH = Path("data/processed/cicids2017_subset.csv")
RAW_2018_DIR = Path("data/raw_2018")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
MAX_ROWS_PER_FILE = 60_000
CAL_FRAC = 0.30
FEW_SHOT_TOTAL = 500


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
    
    df = df.rename(columns=col_map)
    if "Fwd Header Length.1" not in df.columns and "Fwd Header Length" in df.columns:
        df["Fwd Header Length.1"] = df["Fwd Header Length"]

    y_all = (df["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(int)
    X_all = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    X_all = X_all.replace([np.inf, -np.inf], np.nan)

    valid = X_all.notna().all(axis=1)
    X_all = X_all.loc[valid]
    y_all = y_all.loc[valid]

    combined = X_all.copy()
    combined["_y"] = y_all.to_numpy()
    combined = combined.drop_duplicates()

    if len(combined) > MAX_ROWS_PER_FILE:
        combined, _ = train_test_split(
            combined,
            train_size=MAX_ROWS_PER_FILE,
            stratify=combined["_y"],
            random_state=RANDOM_STATE,
        )

    y = combined["_y"].astype(int).to_numpy()
    X = combined[feature_cols].reset_index(drop=True)
    return X, y


def eval_at_threshold(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn = int(((y_true == 0) & (preds == 0)).sum())
    fp = int(((y_true == 0) & (preds == 1)).sum())
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "fpr": float(fpr),
    }


def find_best_few_shot_threshold(y_cal: np.ndarray, probs_cal: np.ndarray, rng: np.random.Generator) -> float:
    b_idx = np.where(y_cal == 0)[0]
    a_idx = np.where(y_cal == 1)[0]
    n_each = min(FEW_SHOT_TOTAL // 2, len(b_idx), len(a_idx))
    pick_b = rng.choice(b_idx, size=n_each, replace=False)
    pick_a = rng.choice(a_idx, size=n_each, replace=False)
    idx = np.concatenate([pick_b, pick_a])

    y_fs = y_cal[idx]
    p_fs = probs_cal[idx]

    candidates = np.unique(np.quantile(p_fs, np.linspace(0.0, 1.0, 201)))
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        score = f1_score(y_fs, (p_fs >= t).astype(int), average="macro", zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def make_plot(results_df: pd.DataFrame, out_path: Path):
    methods = [
        "Default (0.50)",
        "Benign-Only (1% FPR)",
        "Benign-Only (5% FPR)",
        "Few-Shot (500 labels)",
    ]
    short_labels = ["Default\n0.50", "Benign\n1% FPR", "Benign\n5% FPR", "Few-Shot\n500"]
    files = sorted(results_df["dataset"].unique())
    variants = ["With Port (68 feat)", "Without Port (67 feat)"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    x = np.arange(len(methods))
    width = 0.36

    for r_idx, fname in enumerate(files):
        for c_idx, variant in enumerate(variants):
            ax = axes[r_idx, c_idx]
            sub = results_df[(results_df["dataset"] == fname) & (results_df["variant"] == variant)]
            sub = sub.set_index("method").reindex(methods)

            ax.bar(x - width / 2, sub["recall"], width, label="Attack Recall", color="#2563eb")
            ax.bar(x + width / 2, sub["macro_f1"], width, label="Macro-F1", color="#16a34a")

            for i, (rec, f1) in enumerate(zip(sub["recall"], sub["macro_f1"])):
                ax.text(i - width / 2, rec + 0.02, f"{rec:.2f}", ha="center", fontsize=8)
                ax.text(i + width / 2, f1 + 0.02, f"{f1:.2f}", ha="center", fontsize=8)

            auc = sub["roc_auc"].iloc[0]
            ax.set_title(f"{fname} | {variant}\n(ROC-AUC = {auc:.4f})", fontsize=10)
            ax.set_xticks(x)
            ax.set_xticklabels(short_labels, fontsize=8.5)
            ax.set_ylim(0, 1.12)
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            if c_idx == 0:
                ax.set_ylabel("Score")
            if r_idx == 0 and c_idx == 1:
                ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Cross-Dataset Threshold Adaptation: CICIDS2017 to CSE-CIC-IDS2018", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    rng = np.random.default_rng(RANDOM_STATE)
    feature_cols = json.loads((MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    col_map = load_col_map(Path("src/cross_dataset_eval.py"))

    X_train_full, X_test_full, y_train, y_test = load_2017(feature_cols)
    cols_no_port = [c for c in feature_cols if c != "Destination Port"]

    variants = [
        ("With Port (68 feat)", feature_cols),
        ("Without Port (67 feat)", cols_no_port),
    ]

    datasets_2018 = [
        ("02-16-2018", RAW_2018_DIR / "02-16-2018.csv"),
        ("02-21-2018", RAW_2018_DIR / "02-21-2018.csv"),
    ]

    cached_2018 = {}
    for label, path in datasets_2018:
        X_18, y_18 = load_2018_file(path, col_map, feature_cols)
        cached_2018[label] = (X_18, y_18)
        print(f"Loaded {label}: {len(X_18)} rows (BENIGN={(y_18==0).sum()}, ATTACK={(y_18==1).sum()})")

    rows = []
    for variant_name, cols in variants:
        print(f"\nTraining HistGradientBoosting ({variant_name}) on CICIDS2017...")
        model = HistGradientBoostingClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        model.fit(X_train_full[cols], y_train)
        in_domain_probs = model.predict_proba(X_test_full[cols])[:, 1]
        in_domain_f1 = f1_score(y_test, (in_domain_probs >= 0.5).astype(int), average="macro")
        print(f"In-domain 2017 Macro-F1 (t=0.50): {in_domain_f1:.4f}")

        for label, _ in datasets_2018:
            X_18, y_18 = cached_2018[label]
            X_cal, X_eval, y_cal, y_eval = train_test_split(
                X_18[cols], y_18, train_size=CAL_FRAC, stratify=y_18, random_state=RANDOM_STATE
            )
            p_cal = model.predict_proba(X_cal)[:, 1]
            p_eval = model.predict_proba(X_eval)[:, 1]
            auc = float(roc_auc_score(y_eval, p_eval))

            p_cal_b = p_cal[y_cal == 0]
            p_cal_a = p_cal[y_cal == 1]
            print(
                f"  [{label} | {variant_name}] Cal score medians -> "
                f"BENIGN={np.median(p_cal_b):.6f} (p99={np.quantile(p_cal_b, 0.99):.6f}), "
                f"ATTACK={np.median(p_cal_a):.6f}, ROC-AUC(eval)={auc:.4f}"
            )

            thresholds = [
                ("Default (0.50)", 0.50),
                ("Benign-Only (1% FPR)", float(np.quantile(p_cal_b, 0.99))),
                ("Benign-Only (5% FPR)", float(np.quantile(p_cal_b, 0.95))),
                ("Few-Shot (500 labels)", find_best_few_shot_threshold(y_cal, p_cal, rng)),
            ]

            for method_name, thr in thresholds:
                metrics = eval_at_threshold(y_eval, p_eval, thr)
                rows.append(
                    {
                        "dataset": label,
                        "variant": variant_name,
                        "method": method_name,
                        "roc_auc": round(auc, 4),
                        "threshold": round(metrics["threshold"], 6),
                        "macro_f1": round(metrics["macro_f1"], 4),
                        "recall": round(metrics["recall"], 4),
                        "precision": round(metrics["precision"], 4),
                        "fpr": round(metrics["fpr"], 4),
                    }
                )

    results_df = pd.DataFrame(rows)
    csv_out = RESULTS_DIR / "domain_adaptation_results.csv"
    png_out = RESULTS_DIR / "domain_adaptation_comparison.png"
    results_df.to_csv(csv_out, index=False)
    make_plot(results_df, png_out)

    print("\nSummary (held-out 70% CSE-CIC-IDS2018 test split):")
    print(results_df.to_string(index=False))
    print(f"\nSaved CSV: {csv_out}")
    print(f"Saved plot: {png_out}")
    print(
        "\nCaveats: Benign-Only calibration assumes baseline traffic on the target network is free of "
        "unlabeled attacks; Few-Shot calibration assumes a small labeled batch (250 benign + 250 attack) "
        "from the target distribution."
    )


if __name__ == "__main__":
    main()