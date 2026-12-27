<p align="center">
  <img src="assets/aegisflow-logo.png" alt="AegisFlow Logo" width="160" />
</p>

<h1 align="center">AegisFlow</h1>

<p align="center">
  <strong>Explainable Flow-Based Network Intrusion Detection, Robustness &amp; Domain Adaptation</strong><br />
  <a href="https://github.com/afaqmaqpoon/ml-network-ids/actions"><img src="https://github.com/afaqmaqpoon/ml-network-ids/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://afaqmaqpoon.github.io/ml-network-ids/"><img src="https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-00c4d6" alt="Live Demo" /></a>
  <img src="https://img.shields.io/badge/Python-3.12-blue" alt="Python 3.12" />
</p>

<p align="center">
  <a href="https://afaqmaqpoon.github.io/ml-network-ids/"><strong>Try the Live Interactive Demo</strong></a>
  &nbsp;|&nbsp;
  Evaluated across <strong>CICIDS2017</strong>, <strong>CSE-CIC-IDS2018</strong> (4 days), and <strong>UNSW-NB15</strong>
</p>

AegisFlow is an end-to-end, reproducible ML intrusion detection project focused not just on headline accuracy, but on **where flow-based detectors break** (cross-dataset domain shift, tree probability ties, unseen attack families, adversarial mimicry, and overconfident OOD errors) and how to measure, explain, and mitigate those failures on commodity CPU hardware.

---

## Live Demo vs. Local Docker

- **Live Browser Demo (zero install):** [https://afaqmaqpoon.github.io/ml-network-ids/](https://afaqmaqpoon.github.io/ml-network-ids/) showcases the pre-scored `data/sample_flows.csv` dashboard with live filtering and TreeSHAP driver bars.
- **Local Full App (private custom CSVs + styled `.xlsx` export):**

```bash
docker build -t aegisflow .
docker run -p 8000:8000 aegisflow