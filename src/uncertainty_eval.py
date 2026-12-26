import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/processed/cicids2017_subset.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42


def load_data(feature_cols: list[str]) -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    if "label_family" in df.columns:
        df["_family"] = df["label_family"].astype(str).str.strip()
    elif "Label" in df.columns:
        raw = df["Label"].astype(str).str.strip()
        df["_family"] = raw.apply(
            lambda s: "BENIGN" if s.upper() == "BENIGN" else ("DDoS" if "DDOS" in s.upper() else ("PortScan" if "PORTSCAN" in s.upper() else "DoS"))
        )
    else:
        raise ValueError("Expected label_family or Label column in dataset.")
    df["_y"] = (df["_family"].str.upper() != "BENIGN").astype(int)
    for c in feature_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


def eval_policy(y_true: np.ndarray, probs: np.ndarray, abstain: np.ndarray, dataset: str, policy: str) -> dict:
    preds = (probs >= 0.5).astype(int)
    errors = preds != y_true
    total_err = int(errors.sum())
    caught_err = int((errors & abstain).sum())
    decided = ~abstain
    coverage = float(decided.mean())
    sel_err_rate = float(errors[decided].mean()) if decided.sum() > 0 else 0.0
    err_catch = float(caught_err / total_err) if total_err > 0 else 1.0
    return {
        "dataset": dataset,
        "policy": policy,
        "coverage": round(coverage, 4),
        "escalated_pct": round(1.0 - coverage, 4),
        "total_errors": total_err,
        "errors_escalated": caught_err,
        "error_catch_rate": round(err_catch, 4),
        "selective_error_rate": round(sel_err_rate, 4),
    }


def make_plot(res_df: pd.DataFrame, out_path: Path):
    datasets = ["In-Domain (All)", "OOD: Fri DDoS", "OOD: Fri PortScan"]
    policies = ["No Abstain (Baseline)", "Prob Margin (|p-0.5|<0.35)", "IF OOD Gate (p99 Benign)"]
    colors = ["#94a3b8", "#f59e0b", "#0ea5e9"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(datasets))
    w = 0.25

    for idx, (pol, col) in enumerate(zip(policies, colors)):
        sub = res_df[res_df["policy"] == pol].set_index("dataset").reindex(datasets)
        axes[0].bar(x + (idx - 1) * w, sub["error_catch_rate"], w, label=pol, color=col)
        axes[1].bar(x + (idx - 1) * w, sub["selective_error_rate"], w, label=pol, color=col)

    axes[0].set_title("Fraction of Errors Safely Escalated")
    axes[0].set_ylabel("Error Catch Rate (Higher = Better)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(datasets, fontsize=9)
    axes[0].set_ylim(0, 1.12)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].set_title("Error Rate on Auto-Decided Flows")
    axes[1].set_ylabel("Selective Error Rate (Lower = Better)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets, fontsize=9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8)

    fig.suptitle("Uncertainty & OOD Abstention: Stopping Overconfident Errors (v3.9)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    feature_cols = json.loads((MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    df = load_data(feature_cols)

    # Train strictly on Wed BENIGN + DoS (matching the v1.0/v2.6 cross-day split)
    fam_upper = df["_family"].str.upper()
    benign_df = df[fam_upper == "BENIGN"].copy()
    dos_df = df[fam_upper == "DOS"].copy()
    ddos_df = df[fam_upper == "DDOS"].copy()
    scan_df = df[fam_upper == "PORTSCAN"].copy()

    b_train, b_test = train_test_split(benign_df, test_size=0.25, random_state=RANDOM_STATE)
    d_train, d_test = train_test_split(dos_df, test_size=0.25, random_state=RANDOM_STATE)

    train_df = pd.concat([b_train, d_train], ignore_index=True)
    X_tr = train_df[feature_cols]
    y_tr = train_df["_y"].to_numpy()

    print("Training HGB classifier + IsolationForest OOD gate on BENIGN + DoS...")
    clf = HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    clf.fit(X_tr, y_tr)

    # OOD gate fitted on ALL training flows (BENIGN + DoS) to detect unfamiliar traffic distributions
    iso = IsolationForest(n_estimators=150, max_samples=2048, contamination="auto", random_state=RANDOM_STATE, n_jobs=-1)
    iso.fit(X_tr)
    train_scores = -iso.decision_function(X_tr)
    ood_thr = float(np.quantile(train_scores, 0.99))
    print(f"OOD gate threshold (train p99 anomaly score): {ood_thr:.4f}")

    b_test_a, b_test_b = train_test_split(b_test, test_size=0.50, random_state=RANDOM_STATE)
    eval_sets = [
        ("In-Domain (All)", pd.concat([b_test_a, d_test], ignore_index=True)),
        ("OOD: Fri DDoS", pd.concat([b_test_b, ddos_df], ignore_index=True)),
        ("OOD: Fri PortScan", pd.concat([b_test_b, scan_df], ignore_index=True)),
    ]

    rows = []
    for name, edf in eval_sets:
        X_e = edf[feature_cols]
        y_e = edf["_y"].to_numpy()
        probs = clf.predict_proba(X_e)[:, 1]
        anom = -iso.decision_function(X_e)

        abstain_none = np.zeros(len(y_e), dtype=bool)
        abstain_margin = np.abs(probs - 0.5) < 0.35
        abstain_ood = anom >= ood_thr

        rows.append(eval_policy(y_e, probs, abstain_none, name, "No Abstain (Baseline)"))
        rows.append(eval_policy(y_e, probs, abstain_margin, name, "Prob Margin (|p-0.5|<0.35)"))
        rows.append(eval_policy(y_e, probs, abstain_ood, name, "IF OOD Gate (p99 Benign)"))

    res_df = pd.DataFrame(rows)
    csv_out = RESULTS_DIR / "uncertainty_eval_results.csv"
    png_out = RESULTS_DIR / "uncertainty_eval_plot.png"
    res_df.to_csv(csv_out, index=False)
    make_plot(res_df, png_out)

    print("\nSelective Classification / OOD Escalation Results:")
    print(res_df.to_string(index=False))
    print(f"\nSaved CSV: {csv_out}")
    print(f"Saved plot: {png_out}")


if __name__ == "__main__":
    main()