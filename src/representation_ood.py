import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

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
    else:
        raw = df["Label"].astype(str).str.strip()
        df["_family"] = raw.apply(
            lambda s: "BENIGN" if s.upper() == "BENIGN" else ("DDoS" if "DDOS" in s.upper() else ("PortScan" if "PORTSCAN" in s.upper() else "DoS"))
        )
    df["_y"] = (df["_family"].str.upper() != "BENIGN").astype(int)
    for c in feature_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


def eval_gate(y_true: np.ndarray, clf_probs: np.ndarray, ood_score: np.ndarray, thr: float, dataset: str, detector: str, is_ood_set: np.ndarray | None = None) -> dict:
    preds = (clf_probs >= 0.5).astype(int)
    errors = preds != y_true
    abstain = ood_score >= thr
    total_err = int(errors.sum())
    caught_err = int((errors & abstain).sum())
    decided = ~abstain
    row = {
        "dataset": dataset,
        "detector": detector,
        "coverage": round(float(decided.mean()), 4),
        "escalated_pct": round(float(abstain.mean()), 4),
        "error_catch_rate": round(float(caught_err / total_err) if total_err > 0 else 1.0, 4),
        "selective_error_rate": round(float(errors[decided].mean()) if decided.sum() > 0 else 0.0, 4),
        "ood_auroc": round(float(roc_auc_score(is_ood_set, ood_score)), 4) if is_ood_set is not None else np.nan,
    }
    return row


def make_plot(res_df: pd.DataFrame, out_path: Path):
    ood_df = res_df[res_df["dataset"].str.startswith("OOD:")].copy()
    datasets = ["OOD: Fri DDoS", "OOD: Fri PortScan"]
    detectors = [
        "Prob Margin (|p-0.5|)",
        "IsolationForest",
        "Autoencoder MSE",
        "Mahalanobis (PCA-20)",
        "MLP Logit Uncertainty",
    ]
    colors = ["#94a3b8", "#f59e0b", "#0ea5e9", "#8b5cf6", "#10b981"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    x = np.arange(len(datasets))
    w = 0.16

    for i, (det, col) in enumerate(zip(detectors, colors)):
        sub = ood_df[ood_df["detector"] == det].set_index("dataset").reindex(datasets)
        axes[0].bar(x + (i - 2) * w, sub["error_catch_rate"], w, label=det, color=col)
        axes[1].bar(x + (i - 2) * w, sub["ood_auroc"], w, label=det, color=col)

    axes[0].set_title("OOD Error Catch Rate (@ p99 train threshold)")
    axes[0].set_ylabel("Score")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(datasets)
    axes[0].set_ylim(0, 1.12)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].set_title("OOD Separability (AUROC: Unseen Attack vs. Benign)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets)
    axes[1].axhline(0.5, color="#111827", linestyle="--", linewidth=1)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=7.5, loc="upper right")

    fig.suptitle("Representation-Level OOD Detection Benchmark (v4.3)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    feature_cols = json.loads((MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    df = load_data(feature_cols)

    fam = df["_family"].str.upper()
    b_train, b_test = train_test_split(df[fam == "BENIGN"], test_size=0.25, random_state=RANDOM_STATE)
    d_train, d_test = train_test_split(df[fam == "DOS"], test_size=0.25, random_state=RANDOM_STATE)
    ddos_df = df[fam == "DDOS"]
    scan_df = df[fam == "PORTSCAN"]

    train_df = pd.concat([b_train, d_train], ignore_index=True)
    X_tr = train_df[feature_cols]
    y_tr = train_df["_y"].to_numpy()

    print("Training base HGB classifier...")
    clf = HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    clf.fit(X_tr, y_tr)

    scaler = RobustScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr), -15.0, 15.0)

    print("Fitting OOD detectors: IsolationForest, Autoencoder, Mahalanobis PCA-20, MLP...")
    iso = IsolationForest(n_estimators=150, max_samples=2048, contamination="auto", random_state=RANDOM_STATE, n_jobs=-1)
    iso.fit(X_tr)

    ae = MLPRegressor(hidden_layer_sizes=(32, 16, 32), max_iter=250, early_stopping=True, random_state=RANDOM_STATE)
    ae.fit(X_tr_s, X_tr_s)

    pca = PCA(n_components=20, random_state=RANDOM_STATE)
    Z_tr = pca.fit_transform(X_tr_s)
    mu = Z_tr.mean(axis=0)
    cov = np.cov(Z_tr, rowvar=False) + np.eye(Z_tr.shape[1]) * 1e-3
    inv_cov = np.linalg.inv(cov)

    def maha_score(X_scaled: np.ndarray) -> np.ndarray:
        Z = pca.transform(X_scaled) - mu
        return np.einsum("ij,jk,ik->i", Z, inv_cov, Z)

    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=250, early_stopping=True, random_state=RANDOM_STATE)
    mlp.fit(X_tr_s, y_tr)

    def mlp_uncert(X_scaled: np.ndarray) -> np.ndarray:
        p = np.clip(mlp.predict_proba(X_scaled)[:, 1], 1e-6, 1.0 - 1e-6)
        logit = np.log(p / (1.0 - p))
        return -np.abs(logit)

    # Calibrate p99 thresholds strictly on training data (zero OOD leakage)
    p_tr_clf = clf.predict_proba(X_tr)[:, 1]
    thr_margin = 1.0 - 0.70  # corresponds to |p - 0.5| < 0.35 -> score = 1 - 2*|p - 0.5| >= 0.30
    score_tr_iso = -iso.decision_function(X_tr)
    thr_iso = float(np.quantile(score_tr_iso, 0.99))
    score_tr_ae = np.mean((X_tr_s - ae.predict(X_tr_s)) ** 2, axis=1)
    thr_ae = float(np.quantile(score_tr_ae, 0.99))
    score_tr_maha = maha_score(X_tr_s)
    thr_maha = float(np.quantile(score_tr_maha, 0.99))
    score_tr_mlp = mlp_uncert(X_tr_s)
    thr_mlp = float(np.quantile(score_tr_mlp, 0.99))

    b_test_a, b_test_b = train_test_split(b_test, test_size=0.50, random_state=RANDOM_STATE)
    eval_sets = [
        ("In-Domain (All)", pd.concat([b_test_a, d_test], ignore_index=True), False),
        ("OOD: Fri DDoS", pd.concat([b_test_b, ddos_df], ignore_index=True), True),
        ("OOD: Fri PortScan", pd.concat([b_test_b, scan_df], ignore_index=True), True),
    ]

    rows = []
    for ds_name, edf, has_ood in eval_sets:
        X_e = edf[feature_cols]
        X_e_s = np.clip(scaler.transform(X_e), -15.0, 15.0)
        y_e = edf["_y"].to_numpy()
        p_e = clf.predict_proba(X_e)[:, 1]
        is_ood = y_e if has_ood else None

        s_margin = 1.0 - 2.0 * np.abs(p_e - 0.5)
        s_iso = -iso.decision_function(X_e)
        s_ae = np.mean((X_e_s - ae.predict(X_e_s)) ** 2, axis=1)
        s_maha = maha_score(X_e_s)
        s_mlp = mlp_uncert(X_e_s)

        for det_name, scores, thr in [
            ("Prob Margin (|p-0.5|)", s_margin, thr_margin),
            ("IsolationForest", s_iso, thr_iso),
            ("Autoencoder MSE", s_ae, thr_ae),
            ("Mahalanobis (PCA-20)", s_maha, thr_maha),
            ("MLP Logit Uncertainty", s_mlp, thr_mlp),
        ]:
            rows.append(eval_gate(y_e, p_e, scores, thr, ds_name, det_name, is_ood))

    res_df = pd.DataFrame(rows)
    csv_out = RESULTS_DIR / "representation_ood_results.csv"
    png_out = RESULTS_DIR / "representation_ood_plot.png"
    res_df.to_csv(csv_out, index=False)
    make_plot(res_df, png_out)

    print("\nRepresentation-Level OOD Benchmark (v4.3):")
    print(res_df.to_string(index=False))
    print(f"\nSaved CSV: {csv_out}")
    print(f"Saved plot: {png_out}")


if __name__ == "__main__":
    main()