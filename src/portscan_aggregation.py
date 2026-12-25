import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA_PATH = Path("data/processed/cicids2017_subset.csv")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
WINDOW_SIZES = [5, 10, 20, 50]
TARGET_FPR = 0.05


def build_window_features(df_subset: pd.DataFrame, window_size: int, seed: int) -> pd.DataFrame:
    shuffled = df_subset.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_windows = len(shuffled) // window_size
    if n_windows == 0:
        return pd.DataFrame()

    trimmed = shuffled.iloc[: n_windows * window_size].copy()
    trimmed["window_id"] = np.repeat(np.arange(n_windows), window_size)

    agg = trimmed.groupby("window_id").agg(
        unique_dst_ports=("Destination Port", "nunique"),
        mean_pkt_size=("Average Packet Size", "mean"),
        mean_fwd_len=("Fwd Packet Length Mean", "mean"),
    )
    agg["port_diversity_ratio"] = agg["unique_dst_ports"] / float(window_size)
    # Composite heuristic score: high port diversity + tiny packet sizes = scan-like
    agg["scan_score"] = agg["port_diversity_ratio"] / (1.0 + np.log1p(agg["mean_pkt_size"].clip(lower=0)))
    return agg.reset_index(drop=True)


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    # Calibrate strictly on Wednesday BENIGN flows (zero PortScan labels seen)
    wed_benign = df[
        df["Source_File"].str.contains("Wednesday", case=False)
        & (df["Attack_Family"] == "BENIGN")
    ].copy()
    fri_benign = df[
        df["Source_File"].str.contains("PortScan", case=False)
        & (df["Attack_Family"] == "BENIGN")
    ].copy()
    fri_scan = df[df["Attack_Family"] == "PortScan"].copy()

    print(
        f"Flows | Wed BENIGN (cal): {len(wed_benign):,} | "
        f"Fri BENIGN (test): {len(fri_benign):,} | "
        f"Fri PortScan (test): {len(fri_scan):,}"
    )
    print("\nNote: CICIDS2017 ML CSVs omit Source IP and Timestamp.")
    print("This evaluates batch-window aggregation (multi-flow proof-of-concept).\n")

    rows = []
    for w in WINDOW_SIZES:
        cal_w = build_window_features(wed_benign, w, RANDOM_STATE)
        ben_test_w = build_window_features(fri_benign, w, RANDOM_STATE + 1)
        scan_test_w = build_window_features(fri_scan, w, RANDOM_STATE + 2)

        # Calibrate scan_score threshold strictly on Wednesday BENIGN windows (5% target FPR)
        threshold = float(np.quantile(cal_w["scan_score"], 1.0 - TARGET_FPR))

        y_true = np.concatenate([
            np.zeros(len(ben_test_w), dtype=int),
            np.ones(len(scan_test_w), dtype=int),
        ])
        scores = np.concatenate([
            ben_test_w["scan_score"].values,
            scan_test_w["scan_score"].values,
        ])

        auc = roc_auc_score(y_true, scores)
        fri_fpr = float((ben_test_w["scan_score"] >= threshold).mean())
        scan_recall = float((scan_test_w["scan_score"] >= threshold).mean())

        print(
            f"W={w:2d} | ROC-AUC: {auc:.4f} | "
            f"PortScan Recall: {scan_recall*100:5.1f}% | "
            f"Fri BENIGN FPR: {fri_fpr*100:5.1f}% | "
            f"Mean Port Div (BENIGN vs Scan): "
            f"{ben_test_w['port_diversity_ratio'].mean():.3f} vs {scan_test_w['port_diversity_ratio'].mean():.3f} | "
            f"Mean Pkt Size: "
            f"{ben_test_w['mean_pkt_size'].mean():.1f} vs {scan_test_w['mean_pkt_size'].mean():.1f}"
        )

        rows.append(
            {
                "Window_Size": w,
                "Cal_Threshold": round(threshold, 4),
                "ROC_AUC": round(float(auc), 4),
                "PortScan_Window_Recall": round(scan_recall, 4),
                "Fri_Benign_FPR": round(fri_fpr, 4),
                "Benign_Mean_Port_Div": round(float(ben_test_w["port_diversity_ratio"].mean()), 4),
                "Scan_Mean_Port_Div": round(float(scan_test_w["port_diversity_ratio"].mean()), 4),
                "Benign_Mean_Pkt_Size": round(float(ben_test_w["mean_pkt_size"].mean()), 2),
                "Scan_Mean_Pkt_Size": round(float(scan_test_w["mean_pkt_size"].mean()), 2),
            }
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "portscan_aggregation.csv", index=False)

    # Compare single-flow baselines vs. multi-flow window recall
    labels = ["Cross-Day HGB\n(Single Flow)", "IsolationForest\n(Single Flow)"] + [
        f"Window Agg\n(W={w})" for w in WINDOW_SIZES
    ]
    recalls = [1.3, 0.1] + list(res_df["PortScan_Window_Recall"] * 100)
    fprs = [np.nan, 5.0] + list(res_df["Fri_Benign_FPR"] * 100)

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 5))
    bar_colors = ["#c92a2a", "#5f3dc4"] + ["#2b8a3e"] * len(WINDOW_SIZES)
    bars = ax.bar(x, recalls, color=bar_colors, width=0.6)
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("PortScan Detection Rate / Recall (%)")
    ax.set_title("Single-Flow Failure vs. Multi-Flow Window Aggregation (Zero PortScan Labels)")
    ax.grid(axis="y", alpha=0.3)

    for bar, val, fpr in zip(bars, recalls, fprs):
        extra = f"\n(FPR {fpr:.1f}%)" if not np.isnan(fpr) else ""
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.8,
            f"{val:.1f}%{extra}",
            ha="center",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "portscan_aggregation.png", dpi=150)
    plt.close()

    print("\nSaved results/portscan_aggregation.csv and results/portscan_aggregation.png")


if __name__ == "__main__":
    main()