import json
import py_compile
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import predict  # noqa: E402


class DummyModel:
    """Minimal stand-in model so CI tests pass without large .joblib artifacts."""

    def __init__(self, label):
        self.label = label

    def predict(self, X):
        assert not np.isinf(X.to_numpy()).any(), "Inf values were not sanitized"
        assert not np.isnan(X.to_numpy()).any(), "NaN values were not sanitized"
        return np.array([self.label] * len(X))

    def predict_proba(self, X):
        return np.tile([0.1, 0.9], (len(X), 1))


def test_feature_schema_exists():
    schema_path = ROOT / "models" / "feature_columns.json"
    assert schema_path.exists(), "models/feature_columns.json is missing"
    with open(schema_path) as f:
        cols = json.load(f)
    assert isinstance(cols, list) and len(cols) == 68
    assert len(set(cols)) == 68


def test_sample_flows_matches_schema():
    with open(ROOT / "models" / "feature_columns.json") as f:
        feature_cols = json.load(f)

    sample_path = ROOT / "data" / "sample_flows.csv"
    assert sample_path.exists(), "data/sample_flows.csv is missing"
    df = pd.read_csv(sample_path)
    df.columns = df.columns.str.strip()

    assert len(df) == 20
    missing = [c for c in feature_cols if c not in df.columns]
    assert not missing, f"Sample CSV missing columns: {missing[:5]}"
    for forbidden in ("Label", "Attack_Family", "Binary_Label", "Source_File"):
        assert forbidden not in df.columns, f"Leaked column in sample CSV: {forbidden}"


def test_predict_missing_columns_raises(tmp_path, monkeypatch):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"WrongCol": [1, 2, 3]}).to_csv(bad_csv, index=False)

    monkeypatch.setattr(
        predict,
        "load_artifacts",
        lambda mode: (DummyModel(1), ["Destination Port", "Flow Duration"]),
    )
    with pytest.raises(ValueError, match="Missing required feature columns"):
        predict.run_prediction(bad_csv, None, "binary")


def test_predict_sanitizes_inf_and_nan(tmp_path, monkeypatch):
    dirty_csv = tmp_path / "dirty.csv"
    out_csv = tmp_path / "out.csv"
    pd.DataFrame(
        {
            "Destination Port": [80.0, np.nan, 443.0],
            "Flow Duration": [100.0, np.inf, -np.inf],
        }
    ).to_csv(dirty_csv, index=False)

    monkeypatch.setattr(
        predict,
        "load_artifacts",
        lambda mode: (DummyModel(1), ["Destination Port", "Flow Duration"]),
    )
    predict.run_prediction(dirty_csv, out_csv, "binary")

    assert out_csv.exists()
    out_df = pd.read_csv(out_csv)
    assert list(out_df.columns) == ["Prediction", "Confidence"]
    assert len(out_df) == 3
    assert (out_df["Prediction"] == "ATTACK").all()


def test_all_src_scripts_compile():
    py_files = sorted((ROOT / "src").glob("*.py"))
    assert len(py_files) >= 5
    for path in py_files:
        py_compile.compile(str(path), doraise=True)


@pytest.mark.skipif(
    not (ROOT / "models" / "best_binary_model.joblib").exists(),
    reason="Trained .joblib model not committed in CI",
)
def test_end_to_end_binary_local(tmp_path):
    out_csv = tmp_path / "preds_bin.csv"
    predict.run_prediction(ROOT / "data" / "sample_flows.csv", out_csv, "binary")
    out_df = pd.read_csv(out_csv)
    assert len(out_df) == 20
    assert set(out_df["Prediction"]).issubset({"BENIGN", "ATTACK"})