---
title: Sentinel - Agent Anomaly Detection
emoji: 🛰️
colorFrom: blue
colorTo: purple
sdk: streamlit
app_file: app.py
pinned: false
---

# Sentinel: runtime behavioural anomaly detection for AI agents

Role-aware, explainable and lightweight (CPU only) detection of unsafe AI-agent behaviour from tool-call traces.

* Detectors: policy rules + per-role Isolation Forest + bigram/trigram Markov surprise + One-Class SVM, fused into one calibrated risk score.
* Dashboard: live monitor, attack lab, role profiles, benchmark.
* Integrate: src/monitor.py and src/api.py.
* Continuous learning: analyst-confirmed benign traces update role profiles.

Data is simulated (see the project report for stress tests and limitations).
