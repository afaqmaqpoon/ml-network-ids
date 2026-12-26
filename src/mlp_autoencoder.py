import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/processed/cicids2017_subset.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET_FPR = 0.05


def measure_latency_ms_per_1k(model, X_sample: pd.DataFrame, repeats: int = 5) -> float:
    # Warm-up run
    _ = model.predict(X_sample)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = model.predict(X_sample)
        times.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times))
    return mean_ms * (1000.0 / len(X_sample))


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    with open(MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)

    X = df[feature_cols]
    y_bin = df["Binary_Label"]

    # Match exact holdout split from train_models.py
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_bin, test_size=0.20, stratify=y_bin, random_state=RANDOM_STATE
    )

    wed = df[df["Source_File"].str.contains("Wednesday", case=False)]
    fri_ddos = df[df["Source_File"].str.contains("DDos", case=False)]
    fri_scan = df[df["Source_File"].str.contains("PortScan", case=False)]

    # Part 1: Supervised comparison + CPU latency
    print("=== Part 1: Supervised Tree vs. Neural MLP (Binary + Cross-Day + Latency) ===")
    sup_models = {
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.1, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=100,
            max_depth=18,
            n_jobs=-1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "MLPClassifier (64-32)": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        max_iter=150,
                        early_stopping=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    sup_rows = []
    latency_sample = X_test.iloc[:5000]

    for name, builder in sup_models.items():
        t0 = time.perf_counter()
        clf = builder()
        clf.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        preds = clf.predict(X_test)
        f1 = f1_score(y_test, preds, average="macro")
        rec = recall_score(y_test, preds, zero_division=0)
        lat_ms = measure_latency_ms_per_1k(clf, latency_sample)

        # Cross-day (train strictly on Wednesday)
        cross_clf = builder()
        cross_clf.fit(wed[feature_cols], wed["Binary_Label"])
        ddos_rec = recall_score(
            fri_ddos["Binary_Label"], cross_clf.predict(fri_ddos[feature_cols]), zero_division=0
        )
        scan_rec = recall_score(
            fri_scan["Binary_Label"], cross_clf.predict(fri_scan[feature_cols]), zero_division=0
        )

        print(
            f"  {name:22s} | F1: {f1:.4f} | Fri DDoS Rec: {ddos_rec*100:5.1f}% "
            f"| Fri Scan Rec: {scan_rec*100:5.1f}% | Train: {train_sec:4.1f}s "
            f"| Latency: {lat_ms:.2f} ms/1k"
        )
        sup_rows.append(
            {
                "Section": "Supervised",
                "Model": name,
                "InDomain_Macro_F1": round(float(f1), 4),
                "CrossDay_DDoS_Recall": round(float(ddos_rec), 4),
                "CrossDay_PortScan_Recall": round(float(scan_rec), 4),
                "Train_Time_Sec": round(float(train_sec), 2),
                "Latency_ms_per_1k": round(float(lat_ms), 3),
                "AE_ROC_AUC": np.nan,
                "AE_PR_AUC": np.nan,
                "AE_Actual_FPR": np.nan,
                "AE_DoS_Recall": np.nan,
            }
        )

    # Part 2: Unsupervised BENIGN-only Autoencoder (MLPRegressor)
    print("\n=== Part 2: Unsupervised Autoencoder (BENIGN-only, ~5% target FPR) ===")
    benign_df = df[df["Attack_Family"] == "BENIGN"].copy()
    attack_df = df[df["Attack_Family"] != "BENIGN"].copy()

    ben_train, ben_temp = train_test_split(benign_df, test_size=0.30, random_state=RANDOM_STATE)
    ben_val, ben_test = train_test_split(ben_temp, test_size=0.50, random_state=RANDOM_STATE)

    scaler = StandardScaler()
    X_ben_tr = scaler.fit_transform(ben_train[feature_cols])
    X_ben_val = scaler.transform(ben_val[feature_cols])

    t0 = time.perf_counter()
    ae = MLPRegressor(
        hidden_layer_sizes=(32, 16, 32),
        activation="relu",
        max_iter=150,
        early_stopping=True,
        random_state=RANDOM_STATE,
    )
    ae.fit(X_ben_tr, X_ben_tr)
    ae_train_sec = time.perf_counter() - t0

    val_recon = ae.predict(X_ben_val)
    val_mse = np.mean((X_ben_val - val_recon) ** 2, axis=1)
    threshold = float(np.quantile(val_mse, 1.0 - TARGET_FPR))

    test_combined = pd.concat([ben_test, attack_df], ignore_index=True)
    X_test_all = scaler.transform(test_combined[feature_cols])

    t0 = time.perf_counter()
    all_recon = ae.predict(X_test_all)
    ae_lat_ms = ((time.perf_counter() - t0) * 1000.0) * (1000.0 / len(X_test_all))

    all_mse = np.mean((X_test_all - all_recon) ** 2, axis=1)
    y_true = test_combined["Binary_Label"].values
    y_pred = (all_mse >= threshold).astype(int)

    roc_auc = roc_auc_score(y_true, all_mse)
    pr_auc = average_precision_score(y_true, all_mse)
    actual_fpr = float((all_mse[: len(ben_test)] >= threshold).mean())

    fam_rec = {}
    for fam in ["DoS", "DDoS", "PortScan"]:
        mask = (test_combined["Attack_Family"] == fam).values
        fam_rec[fam] = float(y_pred[mask].mean())

    print(
        f"  Autoencoder (32-16-32) | Train: {ae_train_sec:.1f}s | Latency: {ae_lat_ms:.2f} ms/1k"
    )
    print(f"  ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | Actual FPR: {actual_fpr:.4f}")
    print(
        f"  DoS: {fam_rec['DoS']*100:.1f}% | DDoS: {fam_rec['DDoS']*100:.1f}% "
        f"| PortScan: {fam_rec['PortScan']*100:.1f}%"
    )

    sup_rows.append(
        {
            "Section": "Unsupervised",
            "Model": "Autoencoder (32-16-32)",
            "InDomain_Macro_F1": np.nan,
            "CrossDay_DDoS_Recall": round(fam_rec["DDoS"], 4),
            "CrossDay_PortScan_Recall": round(fam_rec["PortScan"], 4),
            "Train_Time_Sec": round(float(ae_train_sec), 2),
            "Latency_ms_per_1k": round(float(ae_lat_ms), 3),
            "AE_ROC_AUC": round(float(roc_auc), 4),
            "AE_PR_AUC": round(float(pr_auc), 4),
            "AE_Actual_FPR": round(float(actual_fpr), 4),
            "AE_DoS_Recall": round(fam_rec["DoS"], 4),
        }
    )

    res_df = pd.DataFrame(sup_rows)
    res_df.to_csv(RESULTS_DIR / "neural_baseline_results.csv", index=False)

    # 2-panel comparison figure: Unsupervised Autoencoder vs. IsolationForest + CPU Latency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    families = ["DoS", "DDoS", "PortScan"]
    iso_vals = [77.4, 32.5, 0.1]  # From v2.2 zero_day_isolation_forest.py
    ae_vals = [fam_rec["DoS"] * 100, fam_rec["DDoS"] * 100, fam_rec["PortScan"] * 100]

    x = np.arange(len(families))
    w = 0.35
    b1 = ax1.bar(x - w / 2, iso_vals, w, label="IsolationForest (v2.2)", color="#5f3dc4")
    b2 = ax1.bar(x + w / 2, ae_vals, w, label="Autoencoder (v2.8)", color="#f08c00")
    ax1.set_ylim(0, 108)
    ax1.set_xticks(x)
    ax1.set_xticklabels(families)
    ax1.set_ylabel("Zero-Day Detection Rate / Recall (%)")
    ax1.set_title("Unsupervised: IsolationForest vs. Autoencoder (~5% FPR)")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)
    for c in (b1, b2):
        ax1.bar_label(c, fmt="%.1f%%", padding=2, fontsize=8)

    sup_df = res_df[res_df["Section"] == "Supervised"]
    bars_lat = ax2.bar(
        sup_df["Model"], sup_df["Latency_ms_per_1k"], color=["#1c7ed6", "#2b8a3e", "#e8590c"]
    )
    ax2.set_ylabel("Inference Latency (ms per 1,000 flows)")
    ax2.set_title("CPU Inference Latency (Lower is Faster)")
    ax2.tick_params(axis="x", rotation=10)
    ax2.grid(axis="y", alpha=0.3)
    ax2.bar_label(bars_lat, fmt="%.2f ms", padding=3, fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "neural_vs_tree_comparison.png", dpi=150)
    plt.close()

    print("\nSaved results/neural_baseline_results.csv and results/neural_vs_tree_comparison.png")


if __name__ == "__main__":
    main()
