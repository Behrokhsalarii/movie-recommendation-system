# Changelog

## 1.0.0 — 2026-12-29

- Rebuilt the recommender around a common model contract and leakage-safe per-user splits.
- Added observed-pair MF, adjusted rating kNN, binary top-N kNN, EASE^R, content and rank-fusion hybrid models.
- Added bootstrap uncertainty, paired Wilcoxon/Holm tests, split sensitivity, cold-start refitting, fairness diagnostics and error analysis.
- Added FastAPI, Streamlit, CLI, Docker, CI configuration, tests and an executed scientific report.
- Added final train+validation refit with validation items excluded from test candidates; test remains untouched.
- Added executable EDA/results notebooks, complete dependency lock, MIT/data license documents, ethics notes and kNN/hybrid sensitivity figures.
- Verified 33 tests, 87.35% core coverage, Ruff, strict mypy, FastAPI and Streamlit locally; remote CI and online business impact remain explicitly unclaimed.
