import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api import app

DATA_PATH = Path("data/processed/cicids2017_subset.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def summarize_ms(latencies_ms: list[float], batch_size: int) -> dict:
    arr = np.asarray(latencies_ms, dtype=float)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean_ms = float(arr.mean())
    fps = (batch_size * 1000.0) / mean_ms if mean_ms > 0 else 0.0
    return {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "p99_ms": round(p99, 3),
        "flows_per_sec": round(fps, 1),
    }


def make_plot(res_df: pd.DataFrame, out_path: Path):
    labels = res_df["mode"].tolist()
    x = np.arange(len(labels))
    w = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].bar(x - w, res_df["p50_ms"], w, label="p50 (median)", color="#0ea5e9")
    axes[0].bar(x, res_df["p95_ms"], w, label="p95", color="#f59e0b")
    axes[0].bar(x + w, res_df["p99_ms"], w, label="p99", color="#ef4444")
    axes[0].set_title("Latency Percentiles (ms per call)")
    axes[0].set_ylabel("Latency (ms, log scale)")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    axes[1].bar(x, res_df["flows_per_sec"], color="#10b981")
    for i, fps in enumerate(res_df["flows_per_sec"]):
        axes[1].text(i, fps * 1.03, f"{fps:.0f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_title("Sustained Throughput (Flows / Second)")
    axes[1].set_ylabel("Flows / sec (log scale)")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("AegisFlow Real-Time Streaming & API Latency Benchmark (v4.2)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    feature_cols = json.loads((MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    df = pd.read_csv(DATA_PATH, nrows=5000)
    X_all = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    models = [
        ("HGB (v1.0)", MODELS_DIR / "best_binary_model.joblib"),
        ("Subspace HGB (v3.8)", MODELS_DIR / "subspace_hardened_model.joblib"),
    ]

    rows = []
    for label, path in models:
        if not path.exists():
            continue
        mdl = joblib.load(path)
        # Warm-up
        _ = mdl.predict_proba(X_all.iloc[:20])

        # Single-flow streaming inference (200 flows)
        lat_single = []
        for i in range(200):
            x_one = X_all.iloc[i : i + 1]
            t0 = time.perf_counter()
            _ = mdl.predict_proba(x_one)
            lat_single.append((time.perf_counter() - t0) * 1000.0)
        rows.append({"mode": f"{label}\n1-flow", "batch_size": 1, **summarize_ms(lat_single, 1)})

        # Micro-batch streaming inference (50 batches of 100 flows)
        lat_batch = []
        for i in range(50):
            xb = X_all.iloc[i * 100 : (i + 1) * 100]
            t0 = time.perf_counter()
            _ = mdl.predict_proba(xb)
            lat_batch.append((time.perf_counter() - t0) * 1000.0)
        rows.append({"mode": f"{label}\n100-flow batch", "batch_size": 100, **summarize_ms(lat_batch, 100)})

    # End-to-end FastAPI POST /predict replay (includes JSON parse + inference + TreeSHAP)
    client = TestClient(app)
    warmup_payload = {"features": {c: float(X_all.iloc[0][c]) for c in feature_cols}}
    client.post("/predict", json=warmup_payload)

    lat_api = []
    attacks_seen = 0
    for i in range(60):
        payload = {"features": {c: float(X_all.iloc[i][c]) for c in feature_cols}}
        t0 = time.perf_counter()
        resp = client.post("/predict", json=payload)
        lat_api.append((time.perf_counter() - t0) * 1000.0)
        if resp.status_code == 200 and resp.json().get("prediction") == "ATTACK":
            attacks_seen += 1

    rows.append({"mode": "FastAPI /predict\n(+TreeSHAP)", "batch_size": 1, **summarize_ms(lat_api, 1)})

    res_df = pd.DataFrame(rows)
    csv_out = RESULTS_DIR / "streaming_benchmark.csv"
    png_out = RESULTS_DIR / "streaming_latency_plot.png"
    res_df.to_csv(csv_out, index=False)
    make_plot(res_df, png_out)

    print("Streaming Replay & Latency Benchmark (v4.2):")
    print(res_df.to_string(index=False))
    print(f"\nAPI replay scored 60 sequential flows ({attacks_seen} flagged ATTACK).")
    print(f"Saved CSV: {csv_out}")
    print(f"Saved plot: {png_out}")


if __name__ == "__main__":
    main()