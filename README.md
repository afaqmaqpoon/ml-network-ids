# ML-Based Network Intrusion Detection System (CICIDS2017)

A reproducible, CPU-friendly Network Intrusion Detection System (IDS) in Python built on a cleaned subset of the **CICIDS2017** dataset. This project benchmarks linear, tree, and boosting classifiers across binary and multi-class detection, checks zero-leakage preprocessing, explains top traffic features, and includes a **cross-day generalization stress test** showing how models behave on unseen attack types.

## Key Finding (Why This Matters)
Standard random train/test splits on CICIDS2017 look almost perfect (**0.9995 Macro-F1** with HistGradientBoosting). However, when trained solely on **Wednesday DoS traffic** and evaluated on **unseen Friday attacks**, performance drops sharply:
- **Unseen Friday DDoS:** Macro-F1 = **0.8716**, Attack Recall = **0.7774** (22% missed)
- **Unseen Friday PortScan:** Macro-F1 = **0.3784**, Attack Recall = **0.0131** (98.7% missed)

This highlights a core real-world limitation in ML-based IDS: high random-split scores do not guarantee generalization to novel attack behaviors captured on different days.

## Dataset & Cleaning Pipeline
Source: [CICIDS2017](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset) (3 daily capture files: `Wednesday-workingHours.pcap_ISCX.csv`, `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`, and `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`).

1. **Combined raw rows:** `1,204,915`
2. **Removed `NaN` / `Inf` rows:** dropped `1,702` rows caused by zero-duration flow-rate calculations -> `1,203,213` rows
3. **Deduplication (leakage prevention):** removed `163,926` exact duplicate flows across files -> `1,039,287` unique flows
4. **Dropped constant columns:** removed `10` zero-variance features
5. **Dropped ultra-rare class:** removed `Heartbleed` (`11` rows, too small for reliable stratified evaluation)
6. **Stratified subset for fast local training:** `150,000` flows (`BENIGN`: 90,470 | `DoS`: 27,964 | `DDoS`: 18,476 | `PortScan`: 13,090)

[results/class_distribution_family.png]

## Model Benchmark (Zero-Leakage Pipelines)
All models were evaluated on an 80/20 stratified split (`random_state=42`). Feature scaling (`StandardScaler`) was fitted only on the training split inside `sklearn.pipeline.Pipeline`, with `class_weight="balanced"`.

### Binary Classification (`BENIGN` vs. `ATTACK`)
| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9693 | 0.9647 | 0.9728 | 0.9682 | 6.2s |
| Decision Tree | 0.9978 | 0.9980 | 0.9974 | 0.9977 | 6.5s |
| Random Forest | 0.9994 | 0.9994 | 0.9994 | 0.9994 | 16.3s |
| **HistGradientBoosting** | **0.9995** | **0.9995** | **0.9995** | **0.9995** | **9.7s** |

### Multi-class Classification (`BENIGN`, `DoS`, `DDoS`, `PortScan`)
| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9741 | 0.9589 | 0.9858 | 0.9718 | 10.1s |
| Decision Tree | 0.9965 | 0.9952 | 0.9982 | 0.9967 | 4.4s |
| **Random Forest** | **0.9994** | **0.9993** | **0.9994** | **0.9994** | **15.0s** |
| HistGradientBoosting | 0.9994 | 0.9993 | 0.9993 | 0.9993 | 9.9s |

## Evaluation & Visuals

| Cross-Day Generalization Stress Test | Top 15 Network Flow Features |
| :---: | :---: |
| [results/cross_day_generalization.png] | [results/feature_importance_top15.png] |

| Binary Confusion Matrix | Binary ROC Curve |
| :---: | :---: |
| [results/confusion_matrix_binary.png] | [results/roc_curve_binary.png] |

[results/confusion_matrix_multiclass.png]

### Top Influential Features (Random Forest)
`Avg Fwd Segment Size` (0.0737), `Fwd Packet Length Max` (0.0651), `Fwd Packet Length Mean` (0.0582), `Init_Win_bytes_backward` (0.0460), `Subflow Fwd Bytes` (0.0456), and `Total Length of Fwd Packets` (0.0422). Because volumetric DoS attacks rely heavily on forward packet sizes while PortScans send minimal probe packets, a DoS-only model fails to recognize PortScan behavior.

## Project Structure
```text
ml-network-ids/
├── data/
│   └── sample_flows.csv     # 20 unlabeled sample flows for quick CLI testing
├── models/
│   └── feature_columns.json # Exact feature ordering for inference
├── results/                 # EDA plots, confusion matrices, ROC, cross-day chart
├── src/
│   ├── explore_data.py      # Raw CSV inspection (shapes, duplicates, NaN/Inf)
│   ├── clean_and_eda.py     # Deduplication, cleaning, stratified sampling, EDA plots
│   ├── train_models.py      # Binary & multi-class benchmark with zero-leakage pipelines
│   ├── evaluate.py          # Evaluation plots, feature importance, cross-day test
│   └── predict.py           # One-command CLI inference script
├── requirements.txt
└── README.md
```

## Quick Start
```bash
# 1. Clone and install dependencies
git clone [https://github.com/afaqmaqpoon/ml-network-ids.git](https://github.com/afaqmaqpoon/ml-network-ids.git)
cd ml-network-ids
python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

# 2. Download CICIDS2017 CSVs into data/raw/ and run the pipeline
python src/explore_data.py
python src/clean_and_eda.py
python src/train_models.py
python src/evaluate.py

# 3. Run CLI inference on the included sample flows
python src/predict.py --input data/sample_flows.csv --mode multiclass
python src/predict.py --input data/sample_flows.csv --mode binary
```

## Limitations & Future Work
- **Offline CSV analysis:** Processes exported flow statistics rather than sniffing live packets.
- **Controlled lab data:** CICIDS2017 was captured in 2017; modern encrypted traffic and novel attacks will introduce distribution shift.
- **Next upgrades:** Add SHAP per-flow explanations, evaluate true cross-dataset transfer (e.g., UNSW-NB15 or CICIDS2018), test adversarial flow perturbations, and integrate live flow capture with Zeek or Scapy.