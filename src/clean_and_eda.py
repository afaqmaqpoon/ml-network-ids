from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Target max rows per file-clean subset so laptop training stays fast
MAX_ROWS = 150_000
RANDOM_STATE = 42


def map_family(label: str) -> str:
    if label == "BENIGN":
        return "BENIGN"
    if label == "DDoS":
        return "DDoS"
    if label == "PortScan":
        return "PortScan"
    if label.startswith("DoS"):
        return "DoS"
    return label


def main() -> None:
    frames = []
    for path in sorted(RAW_DIR.glob("*.csv")):
        print(f"Reading {path.name}...")
        df = pd.read_csv(path, low_memory=False)
        df.columns = df.columns.str.strip()
        df["Source_File"] = path.stem  # Kept for cross-day test later
        frames.append(df)

    full_df = pd.concat(frames, ignore_index=True)
    initial_rows = len(full_df)
    print(f"\nCombined raw rows: {initial_rows:,}")

    # 1. Replace Inf with NaN, then drop rows with NaN
    feature_cols = [c for c in full_df.columns if c not in ("Label", "Source_File")]
    full_df[feature_cols] = full_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    full_df = full_df.dropna().copy()
    print(f"After removing NaN/Inf: {len(full_df):,} rows")

    # 2. Drop exact duplicate flows (based on features + label)
    full_df = full_df.drop_duplicates(subset=feature_cols + ["Label"]).copy()
    print(f"After removing duplicates: {len(full_df):,} rows")

    # 3. Drop constant columns (zero variance gives no ML signal)
    constant_cols = [c for c in feature_cols if full_df[c].nunique() <= 1]
    if constant_cols:
        print(f"Dropping {len(constant_cols)} constant columns: {constant_cols}")
        full_df = full_df.drop(columns=constant_cols)

    # 4. Drop Heartbleed (only 11 rows, too rare for reliable evaluation)
    before_rare = len(full_df)
    full_df = full_df[full_df["Label"] != "Heartbleed"].copy()
    print(f"Dropped Heartbleed rows: {before_rare - len(full_df)}")

    # 5. Add clean target columns
    full_df["Attack_Family"] = full_df["Label"].apply(map_family)
    full_df["Binary_Label"] = (full_df["Label"] != "BENIGN").astype(int)

    # 6. Plot full cleaned attack-family distribution (before sampling)
    plt.figure(figsize=(8, 5))
    order = full_df["Attack_Family"].value_counts().index
    sns.countplot(data=full_df, x="Attack_Family", order=order, hue="Attack_Family", legend=False)
    plt.title("Cleaned CICIDS2017 Subset: Attack Family Distribution")
    plt.xlabel("Traffic Category")
    plt.ylabel("Number of Unique Flows")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "class_distribution_family.png", dpi=150)
    plt.close()

    # 7. Plot binary imbalance (Normal vs Attack)
    plt.figure(figsize=(6, 4))
    counts = full_df["Binary_Label"].value_counts().sort_index()
    plt.bar(["BENIGN (0)", "ATTACK (1)"], counts.values, color=["#2b8a3e", "#c92a2a"])
    plt.title("Binary Class Balance (Cleaned Data)")
    plt.ylabel("Number of Unique Flows")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "class_distribution_binary.png", dpi=150)
    plt.close()

    # 8. Build a stratified sample of up to MAX_ROWS for fast local training
    if len(full_df) > MAX_ROWS:
        sampled_df = (
            full_df.groupby("Label", group_keys=False)
            .apply(
                lambda g: g.sample(
                    n=max(1, int(round(len(g) / len(full_df) * MAX_ROWS))),
                    random_state=RANDOM_STATE,
                ),
                include_groups=False,
            )
            .copy()
        )
        # Re-attach Label column dropped by include_groups=False
        sampled_df["Label"] = full_df.loc[sampled_df.index, "Label"].values
    else:
        sampled_df = full_df.copy()

    sampled_df = sampled_df.reset_index(drop=True)
    out_path = PROCESSED_DIR / "cicids2017_subset.csv"
    sampled_df.to_csv(out_path, index=False)

    print(f"\nSaved stratified subset to {out_path} ({len(sampled_df):,} rows)")
    print("\nSubset Attack_Family distribution:")
    print(sampled_df["Attack_Family"].value_counts().to_string())
    print("\nSubset detailed Label distribution:")
    print(sampled_df["Label"].value_counts().to_string())
    print(f"\nSaved EDA plots to {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()