from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")


def inspect_all_files(raw_dir: Path) -> None:
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {raw_dir.resolve()}.")
        return

    for path in csv_files:
        print("=" * 60)
        print(f"FILE: {path.name}")
        df = pd.read_csv(path, low_memory=False)
        df.columns = df.columns.str.strip()

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        nan_count = df.isna().sum().sum()
        inf_count = np.isinf(df[numeric_cols]).sum().sum()

        print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
        print(f"Duplicates: {df.duplicated().sum():,}")
        print(f"NaN values: {nan_count:,} | Inf values: {inf_count:,}")

        if "Label" in df.columns:
            print("\nClass distribution:")
            print(df["Label"].value_counts().to_string())
        else:
            print("Warning: No 'Label' column found.")


if __name__ == "__main__":
    inspect_all_files(RAW_DIR)