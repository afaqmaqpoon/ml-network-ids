import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

DATA_2017_PATH = Path("data/processed/cicids2017_subset.csv")
RAW_2018_DIR = Path("data/raw_2018")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
MAX_ROWS_PER_FILE = 60_000

# Standard CICFlowMeter v3 (2018) -> v1 (2017) feature mapping
COL_MAP_2018_TO_2017 = {
    "Dst Port": "Destination Port",
    "Flow Duration": "Flow Duration",
    "Tot Fwd Pkts": "Total Fwd Packets",
    "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets",
    "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Fwd Pkt Len Max": "Fwd Packet Length Max",
    "Fwd Pkt Len Min": "Fwd Packet Length Min",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean",
    "Fwd Pkt Len Std": "Fwd Packet Length Std",
    "Bwd Pkt Len Max": "Bwd Packet Length Max",
    "Bwd Pkt Len Min": "Bwd Packet Length Min",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean",
    "Bwd Pkt Len Std": "Bwd Packet Length Std",
    "Flow Byts/s": "Flow Bytes/s",
    "Flow Pkts/s": "Flow Packets/s",
    "Flow IAT Mean": "Flow IAT Mean",
    "Flow IAT Std": "Flow IAT Std",
    "Flow IAT Max": "Flow IAT Max",
    "Flow IAT Min": "Flow IAT Min",
    "Fwd IAT Tot": "Fwd IAT Total",
    "Fwd IAT Mean": "Fwd IAT Mean",
    "Fwd IAT Std": "Fwd IAT Std",
    "Fwd IAT Max": "Fwd IAT Max",
    "Fwd IAT Min": "Fwd IAT Min",
    "Bwd IAT Tot": "Bwd IAT Total",
    "Bwd IAT Mean": "Bwd IAT Mean",
    "Bwd IAT Std": "Bwd IAT Std",
    "Bwd IAT Max": "Bwd IAT Max",
    "Bwd IAT Min": "Bwd IAT Min",
    "Fwd PSH Flags": "Fwd PSH Flags",
    "Fwd Header Len": "Fwd Header Length",
    "Bwd Header Len": "Bwd Header Length",
    "Fwd Pkts/s": "Fwd Packets/s",
    "Bwd Pkts/s": "Bwd Packets/s",
    "Pkt Len Min": "Min Packet Length",
    "Pkt Len Max": "Max Packet Length",
    "Pkt Len Mean": "Packet Length Mean",
    "Pkt Len Std": "Packet Length Std",
    "Pkt Len Var": "Packet Length Variance",
    "FIN Flag Cnt": "FIN Flag Count",
    "SYN Flag Cnt": "SYN Flag Count",
    "RST Flag Cnt": "RST Flag Count",
    "PSH Flag Cnt": "PSH Flag Count",
    "ACK Flag Cnt": "ACK Flag Count",
    "URG Flag Cnt": "URG Flag Count",
    "ECE Flag Cnt": "ECE Flag Count",
    "Down/Up Ratio": "Down/Up Ratio",
    "Pkt Size Avg": "Average Packet Size",
    "Fwd Seg Size Avg": "Avg Fwd Segment Size",
    "Bwd Seg Size Avg": "Avg Bwd Segment Size",
    "Subflow Fwd Pkts": "Subflow Fwd Packets",
    "Subflow Fwd Byts": "Subflow Fwd Bytes",
    "Subflow Bwd Pkts": "Subflow Bwd Packets",
    "Subflow Bwd Byts": "Subflow Bwd Bytes",
    "Init Fwd Win Byts": "Init_Win_bytes_forward",
    "Init Bwd Win Byts": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
    "Active Mean": "Active Mean",
    "Active Std": "Active Std",
    "Active Max": "Active Max",
    "Active Min": "Active Min",
    "Idle Mean": "Idle Mean",
    "Idle Std": "Idle Std",
    "Idle Max": "Idle Max",
    "Idle Min": "Idle Min",
}


def load_and_align_2018(path: Path, feature_cols: list[str]) -> pd.DataFrame:
    print(f"\nReading {path.name}...")
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()

    # Remove repeated header rows present in some 2018 CSVs
    if "Label" in df.columns:
        df = df[df["Label"] != "Label"].copy()

    df = df.rename(columns=COL_MAP_2018_TO_2017)

    # CICIDS2017 contains a known duplicate column 'Fwd Header Length.1'
    if "Fwd Header Length.1" in feature_cols and "Fwd Header Length.1" not in df.columns:
        if "Fwd Header Length" in df.columns:
            df["Fwd Header Length.1"] = df["Fwd Header Length"]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        print(f"  Warning: {len(missing)} unmapped 2017 columns: {missing}")

    # Convert mapped features to numeric safely
    present_cols = [c for c in feature_cols if c in df.columns]
    for c in present_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df[present_cols] = df[present_cols].replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna(subset=present_cols + ["Label"]).copy()
    df = df.drop_duplicates(subset=present_cols + ["Label"]).copy()
    print(f"  Cleaned: {before:,} -> {len(df):,} unique valid rows")

    # Binary label: Benign = 0, everything else = 1
    df["Binary_Label"] = (df["Label"].str.strip().str.lower() != "benign").astype(int)
    print("  Labels:", df["Label"].value_counts().to_dict())

    # Stratified subsample if file is huge so CPU evaluation stays fast
    if len(df) > MAX_ROWS_PER_FILE:
        df = (
            df.groupby("Label", group_keys=False)
            .apply(
                lambda g: g.sample(
                    n=max(1, int(round(len(g) / len(df) * MAX_ROWS_PER_FILE))),
                    random_state=RANDOM_STATE,
                ),
                include_groups=False,
            )
            .copy()
        )
        df["Label"] = df.index.map(lambda _: None)  # placeholder avoided below
        # Re-read label not needed since Binary_Label is preserved
        df = df.reset_index(drop=True)
        print(f"  Subsampled to {len(df):,} rows for evaluation")

    return df


def evaluate_on_df(model, df_eval: pd.DataFrame, cols: list[str], model_name: str, dataset_name: str) -> dict:
    X_ev = df_eval[cols]
    y_ev = df_eval["Binary_Label"].values
    proba = model.predict_proba(X_ev)
    preds = proba.argmax(axis=1)
    max_conf = proba.max(axis=1)

    f1 = f1_score(y_ev, preds, average="macro", zero_division=0)
    prec = precision_score(y_ev, preds, zero_division=0)
    rec = recall_score(y_ev, preds, zero_division=0)
    auc = roc_auc_score(y_ev, proba[:, 1]) if len(np.unique(y_ev)) > 1 else np.nan
    fpr = float((preds[y_ev == 0] == 1).mean()) if (y_ev == 0).any() else np.nan
    wrong_mask = preds != y_ev
    mean_conf_wrong = float(max_conf[wrong_mask].mean()) if wrong_mask.any() else 0.0

    print(
        f"  {model_name:24s} | Macro-F1: {f1:.4f} | ROC-AUC: {auc:.4f} "
        f"| Attack Rec: {rec*100:5.1f}% | Benign FPR: {fpr*100:5.1f}% "
        f"| Conf(Wrong): {mean_conf_wrong:.3f}"
    )
    return {
        "Dataset": dataset_name,
        "Model": model_name,
        "Macro_F1": round(float(f1), 4),
        "ROC_AUC": round(float(auc), 4),
        "Precision": round(float(prec), 4),
        "Attack_Recall": round(float(rec), 4),
        "Benign_FPR": round(float(fpr), 4),
        "Mean_Conf_Wrong": round(mean_conf_wrong, 4),
    }


def main() -> None:
    with open(MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)

    csv_2018 = sorted(RAW_2018_DIR.glob("*.csv"))
    if not csv_2018:
        raise FileNotFoundError(f"No CSVs found in {RAW_2018_DIR.resolve()}")

    df_2017 = pd.read_csv(DATA_2017_PATH)
    no_port_cols = [c for c in feature_cols if c != "Destination Port"]

    print(f"Loaded CICIDS2017 training subset ({len(df_2017):,} rows, {len(feature_cols)} features).")
    model_with_port = joblib.load(MODELS_DIR / "best_binary_model.joblib")

    print("Training 2017 No-Port HistGradientBoosting for apples-to-apples 2018 transfer...")
    model_no_port = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.1, class_weight="balanced", random_state=RANDOM_STATE
    )
    model_no_port.fit(df_2017[no_port_cols], df_2017["Binary_Label"])

    rows = []
    for path in csv_2018:
        df_ev = load_and_align_2018(path, feature_cols)
        shared_with_port = [c for c in feature_cols if c in df_ev.columns]
        shared_no_port = [c for c in no_port_cols if c in df_ev.columns]

        ds_name = "2018 DoS (02-16)" if "02-16" in path.name else (
            "2018 DDoS (02-21)" if "02-21" in path.name else path.stem
        )
        print(f"\n=== Zero-Shot Transfer: CICIDS2017 -> {ds_name} ({len(shared_with_port)}/{len(feature_cols)} cols matched) ===")
        if len(shared_with_port) == len(feature_cols):
            rows.append(evaluate_on_df(model_with_port, df_ev, feature_cols, "HGB (With Port)", ds_name))
        else:
            print("  Skipping With-Port model due to missing columns.")

        if len(shared_no_port) == len(no_port_cols):
            rows.append(evaluate_on_df(model_no_port, df_ev, no_port_cols, "HGB (Without Port)", ds_name))
        else:
            print("  Skipping No-Port model due to missing columns.")

    if not rows:
        print("\nNo evaluations completed; check unmapped columns printed above.")
        return

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "cross_dataset_2018_results.csv", index=False)

    # Bar chart comparing 2017 Same-Day reference vs 2018 transfer
    pivot_f1 = res_df.pivot(index="Dataset", columns="Model", values="Macro_F1")
    ax = pivot_f1.plot(kind="bar", figsize=(8, 5), color=["#1c7ed6", "#f08c00"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Macro-F1 Score")
    ax.set_title("True Cross-Dataset Transfer: CICIDS2017 -> CSE-CIC-IDS2018")
    ax.tick_params(axis="x", rotation=10)
    ax.axhline(0.9995, color="#2b8a3e", linestyle="--", linewidth=1.2, label="2017 Same-Day Ref (0.9995)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "cross_dataset_2018_comparison.png", dpi=150)
    plt.close()

    print("\nSaved results/cross_dataset_2018_results.csv and results/cross_dataset_2018_comparison.png")


if __name__ == "__main__":
    main()