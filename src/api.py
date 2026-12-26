import io
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
MAX_SHAP_ROWS = 50

app = FastAPI(
    title="ML-Based Network IDS API",
    description="Binary intrusion detection with confidence scores and TreeSHAP explanations.",
    version="3.5",
)

MODEL = None
FEATURE_COLS: list[str] = []
EXPLAINER = None


def load_resources() -> None:
    global MODEL, FEATURE_COLS, EXPLAINER
    schema_path = MODELS_DIR / "feature_columns.json"
    model_path = MODELS_DIR / "best_binary_model.joblib"

    if schema_path.exists():
        with open(schema_path) as f:
            FEATURE_COLS = json.load(f)

    if model_path.exists():
        MODEL = joblib.load(model_path)
        try:
            import shap

            EXPLAINER = shap.TreeExplainer(MODEL)
        except Exception:
            EXPLAINER = None


def extract_top_reasons(X: pd.DataFrame, max_rows: int = MAX_SHAP_ROWS) -> list[list[dict[str, Any]]]:
    if EXPLAINER is None or len(X) == 0:
        return [[] for _ in range(len(X))]

    n_explain = min(len(X), max_rows)
    shap_values = EXPLAINER(X.iloc[:n_explain]).values
    reasons_per_row: list[list[dict[str, Any]]] = []

    for row_sv in shap_values:
        top_idx = np.argsort(np.abs(row_sv))[::-1][:3]
        reasons_per_row.append(
            [
                {
                    "feature": FEATURE_COLS[int(i)],
                    "shap_value": round(float(row_sv[int(i)]), 4),
                }
                for i in top_idx
            ]
        )

    if len(X) > n_explain:
        reasons_per_row.extend([[] for _ in range(len(X) - n_explain)])
    return reasons_per_row


load_resources()


class FlowRequest(BaseModel):
    features: dict[str, float]


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>ML Network IDS Dashboard</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 1120px; margin: 40px auto; padding: 0 16px; background: #f8f9fa; color: #212529; }
    .card { background: #fff; padding: 24px; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
    button { background: #1c7ed6; color: #fff; border: none; padding: 10px 18px; border-radius: 6px; cursor: pointer; font-weight: 600; }
    button:hover { background: #1971c2; }
    table { width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 14px; }
    th, td { padding: 8px 10px; border-bottom: 1px solid #dee2e6; text-align: left; vertical-align: top; }
    .attack { color: #c92a2a; font-weight: 700; }
    .benign { color: #2b8a3e; font-weight: 700; }
    .reason { display: inline-block; padding: 2px 8px; margin: 2px 4px 2px 0; border-radius: 12px; font-size: 12px; background: #f1f3f5; }
    .reason-pos { background: #ffe3e3; color: #a51111; }
    .reason-neg { background: #d3f9d8; color: #1b6b2b; }
  </style>
</head>
<body>
  <div class="card">
    <h2>ML-Based Network IDS</h2>
    <p>Upload a network flow CSV (matching the 68 CICIDS2017 features) to score flows with live TreeSHAP reason codes.</p>
    <input type="file" id="csvFile" accept=".csv" />
    <button onclick="runScan()">Scan Flows</button>
    <div id="summary" style="margin-top: 16px; font-weight: 600;"></div>
    <table id="resultsTable" style="display:none;">
      <thead><tr><th>#</th><th>Prediction</th><th>Confidence</th><th>Top 3 SHAP Drivers</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>
  <script>
    async function runScan() {
      const input = document.getElementById('csvFile');
      if (!input.files.length) { alert('Choose a CSV file first (e.g., data/sample_flows.csv)'); return; }
      const formData = new FormData();
      formData.append('file', input.files[0]);
      const res = await fetch('/predict-csv', { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok) { alert(data.detail || 'Error scoring CSV'); return; }
      const shapNote = data.shap_enabled ? 'SHAP: ON' : 'SHAP: OFF';
      document.getElementById('summary').textContent =
        `Scored ${data.total_flows} flows | ATTACK: ${data.summary.ATTACK || 0} | BENIGN: ${data.summary.BENIGN || 0} | ${shapNote}`;
      const tbody = document.querySelector('#resultsTable tbody');
      tbody.innerHTML = '';
      data.predictions.slice(0, 50).forEach((row, idx) => {
        const cls = row.prediction === 'ATTACK' ? 'attack' : 'benign';
        const chips = (row.top_reasons || []).map(r => {
          const sign = r.shap_value >= 0 ? '+' : '';
          const rCls = r.shap_value >= 0 ? 'reason reason-pos' : 'reason reason-neg';
          return `<span class="${rCls}">${r.feature} (${sign}${r.shap_value.toFixed(2)})</span>`;
        }).join('');
        tbody.innerHTML += `<tr><td>${idx}</td><td class="${cls}">${row.prediction}</td><td>${(row.confidence * 100).toFixed(2)}%</td><td>${chips || '-'}</td></tr>`;
      });
      document.getElementById('resultsTable').style.display = 'table';
    }
  </script>
</body>
</html>"""


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "feature_count": len(FEATURE_COLS),
        "shap_enabled": EXPLAINER is not None,
    }


@app.post("/predict")
def predict_single(req: FlowRequest) -> dict[str, Any]:
    if MODEL is None or not FEATURE_COLS:
        raise HTTPException(status_code=503, detail="Model not loaded. Run src/train_models.py first.")

    row = {col: req.features.get(col, 0.0) for col in FEATURE_COLS}
    X = pd.DataFrame([row]).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    pred = int(MODEL.predict(X)[0])
    proba = MODEL.predict_proba(X)[0]
    label = "ATTACK" if pred == 1 else "BENIGN"
    confidence = float(proba.max())
    top_reasons = extract_top_reasons(X, max_rows=1)[0]

    return {
        "prediction": label,
        "confidence": round(confidence, 4),
        "top_reasons": top_reasons,
    }


@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    if MODEL is None or not FEATURE_COLS:
        raise HTTPException(status_code=503, detail="Model not loaded. Run src/train_models.py first.")

    content = await file.read()
    df = pd.read_csv(io.BytesIO(content), low_memory=False)
    df.columns = df.columns.str.strip()

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400, detail=f"Missing required columns ({len(missing)}): {missing[:5]}"
        )

    X = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    preds = MODEL.predict(X)
    probs = MODEL.predict_proba(X).max(axis=1)
    reasons_list = extract_top_reasons(X, max_rows=MAX_SHAP_ROWS)

    labels = ["ATTACK" if int(p) == 1 else "BENIGN" for p in preds]
    summary = {
        "ATTACK": int(sum(1 for l in labels if l == "ATTACK")),
        "BENIGN": int(sum(1 for l in labels if l == "BENIGN")),
    }
    predictions = [
        {
            "prediction": l,
            "confidence": round(float(c), 4),
            "top_reasons": r,
        }
        for l, c, r in zip(labels, probs, reasons_list)
    ]
    return {
        "total_flows": len(predictions),
        "shap_enabled": EXPLAINER is not None,
        "summary": summary,
        "predictions": predictions,
    }