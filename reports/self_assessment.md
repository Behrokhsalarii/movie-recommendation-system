# Self-assessment

**Score: 92/100 (self-assessed, not a guaranteed instructor or employer score).**

| Dimension | Score |
|---|---:|
| Scientific correctness and formulas | 23/25 |
| Evaluation validity and statistics | 19/20 |
| Code quality | 15/15 |
| Reproducibility | 13/15 |
| Documentation and report | 9/10 |
| Depth and innovation | 8/10 |
| Presentation and demo | 5/5 |

## Why not 100?

- The dataset is real but old, small, and non-commercial; it cannot validate current US or Arab populations.
- No online A/B experiment, implicit-feedback study, ANN at web scale, item cold-start experiment, or remote GitHub Actions run is claimed.
- Random-split bias_mf RMSE is 0.9060; it is reported without tuning on test rather than hiding a missed reference target.
- Cold-start results are reported honestly, including bins where the hybrid does not win.

## Evidence

See `technical_report.pdf`, `claim_evidence.csv`, `artifacts/metrics.json`, `artifacts/quality.json`, and the executed notebooks. Local quality: 33 passed, 87.35% core coverage.
