import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path("data/processed/cicids2017_subset.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DROP_COLS = ["Label", "Attack_Family", "Binary_Label", "Source_File"]
RANDOM_STATE = 42


def get_models() -> dict:
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=12,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=18,
            n_jobs=-1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }


def benchmark_task(X: pd.DataFrame, y: pd.Series, task_name: str, save_name: str) -> list[dict]:
    print(f"\n{'=' * 65}")
    print(f"TASK: {task_name.upper()}")
    print(f"{'=' * 65}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    models = get_models()
    rows = []
    best_model = None
    best_name = ""
    best_f1 = -1.0

    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        train_sec = time.time() - start

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        print(
            f"{name:22s} | Acc: {acc:.4f} | Prec: {prec:.4f} | "
            f"Rec: {rec:.4f} | Macro-F1: {f1:.4f} | {train_sec:.1f}s"
        )

        rows.append(
            {
                "Task": task_name,
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision_Macro": round(prec, 4),
                "Recall_Macro": round(rec, 4),
                "F1_Macro": round(f1, 4),
                "Train_Time_Sec": round(train_sec, 2),
            }
        )

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_model = model

    joblib.dump(best_model, MODELS_DIR / save_name)
    print(f"-> Saved best model ({best_name}, Macro-F1={best_f1:.4f}) to models/{save_name}")
    return rows


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    X = df[feature_cols]

    # Save exact feature column order for predict.py later
    with open(MODELS_DIR / "feature_columns.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    all_results = []
    all_results.extend(
        benchmark_task(X, df["Binary_Label"], "binary", "best_binary_model.joblib")
    )
    all_results.extend(
        benchmark_task(X, df["Attack_Family"], "multiclass", "best_multiclass_model.joblib")
    )

    results_df = pd.DataFrame(all_results)
    out_csv = RESULTS_DIR / "model_comparison.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\nSaved full comparison table to {out_csv}")


if __name__ == "__main__":
    main()