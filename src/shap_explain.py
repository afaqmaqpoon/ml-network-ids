import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/processed/cicids2017_subset.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SHAP_SAMPLE_SIZE = 1000  # Fast on laptop CPU while statistically stable


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    with open(MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)

    X = df[feature_cols]
    y = df["Binary_Label"]

    # Match the exact split from train_models.py so SHAP explains UNSEEN test flows
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Take a stratified subsample of X_test for fast CPU computation
    X_sample, _, y_sample, _ = train_test_split(
        X_test,
        y_test,
        train_size=SHAP_SAMPLE_SIZE,
        stratify=y_test,
        random_state=RANDOM_STATE,
    )

    print("Loading best binary model (HistGradientBoosting)...")
    model = joblib.load(MODELS_DIR / "best_binary_model.joblib")

    print(f"Computing TreeSHAP values on {len(X_sample):,} held-out test flows...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)

    # 1. Global SHAP Beeswarm Plot (magnitude + direction of impact)
    plt.figure()
    shap.plots.beeswarm(shap_values, max_display=15, show=False)
    plt.title("SHAP Summary (Top 15 Features Pushing Toward ATTACK)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Global Mean |SHAP| Bar Chart
    plt.figure()
    shap.plots.bar(shap_values, max_display=15, show=False)
    plt.title("Global Feature Impact (Mean |SHAP Value|)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "shap_importance_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Local Waterfall Plot for one True Positive ATTACK flow
    preds = model.predict(X_sample)
    tp_indices = np.where((y_sample.values == 1) & (preds == 1))[0]
    if len(tp_indices) > 0:
        idx = int(tp_indices[0])
        plt.figure()
        shap.plots.waterfall(shap_values[idx], max_display=12, show=False)
        plt.title("Local Explanation: Single Flagged Attack Flow (True Positive)")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "shap_waterfall_attack.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved local waterfall explanation for test sample index {idx}.")

    # Print Top 10 features by Mean |SHAP|
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    ranking = pd.Series(mean_abs, index=feature_cols).sort_values(ascending=False)
    print("\n=== Top 10 Features by Mean |SHAP| (Test Set) ===")
    print(ranking.head(10).round(4).to_string())
    print(f"\nSaved 3 SHAP plots to {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()