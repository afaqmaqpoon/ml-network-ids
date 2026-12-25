import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path("models")


def load_artifacts(mode: str):
    model_file = (
        MODELS_DIR / "best_binary_model.joblib"
        if mode == "binary"
        else MODELS_DIR / "best_multiclass_model.joblib"
    )
    if not model_file.exists():
        raise FileNotFoundError(
            f"Model not found at {model_file}. Run `python src/train_models.py` first."
        )
    with open(MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)
    model = joblib.load(model_file)
    return model, feature_cols


def run_prediction(input_path: Path, output_path: Path | None, mode: str) -> None:
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    df = pd.read_csv(input_path, low_memory=False)
    df.columns = df.columns.str.strip()

    model, feature_cols = load_artifacts(mode)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns ({len(missing)}): {missing[:5]}...")

    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    preds = model.predict(X)

    if mode == "binary":
        readable_preds = ["ATTACK" if int(p) == 1 else "BENIGN" for p in preds]
    else:
        readable_preds = list(preds)

    result_df = pd.DataFrame({"Prediction": readable_preds})

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        result_df["Confidence"] = np.round(probs.max(axis=1), 4)

    print(f"\nProcessed {len(result_df):,} network flows from {input_path.name} (mode: {mode})")
    print("\nPrediction summary:")
    print(result_df["Prediction"].value_counts().to_string())
    print("\nFirst 10 predictions:")
    print(result_df.head(10).to_string(index=True))

    if output_path is not None:
        result_df.to_csv(output_path, index=False)
        print(f"\nSaved full predictions to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ML-Based Network IDS CLI Inference")
    parser.add_argument("--input", required=True, help="Path to input network flow CSV")
    parser.add_argument("--output", default=None, help="Optional path to save predictions CSV")
    parser.add_argument(
        "--mode",
        choices=["binary", "multiclass"],
        default="multiclass",
        help="Prediction mode: binary (BENIGN/ATTACK) or multiclass (attack families)",
    )
    args = parser.parse_args()
    run_prediction(
        Path(args.input),
        Path(args.output) if args.output else None,
        args.mode,
    )


if __name__ == "__main__":
    main()