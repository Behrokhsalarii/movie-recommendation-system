# Context-aware Movie Recommender

> Reproducible applied science + production engineering on **real MovieLens-100k data**.

A GitHub-ready recommender project with a common model contract, leakage-safe temporal evaluation, statistical uncertainty, cold-start analysis, an explainable API, and a Streamlit demo.

## Headline results (executed, not estimated)

- **Validation-selected ranking model:** `ease` — temporal test NDCG@10 **0.1303** (95% CI [0.1184, 0.1440]).
- **Best rating model:** `bias_mf` — RMSE **0.9647**, MAE **0.7670**.
- **Evaluation:** 840 eligible ranking users and 9,988 held-out ratings; 12 models in one harness.
- **Quality:** 33 passed; 87.35% core coverage; see `reports/artifacts/quality.json` for Ruff and strict mypy status.
- **Evidence-based self-assessment:** **92/100**; deductions and unperformed experiments are listed in [self_assessment.md](reports/self_assessment.md).

![Held-out model comparison with bootstrap intervals](reports/artifacts/figures/fig02_model_comparison.png)

See [the technical report](reports/technical_report.pdf) for formulas, limitations, figures, references, and the self-assessment. The [claim-evidence map](reports/claim_evidence.csv) links each major claim to an executed artifact.

## Quick start

```bash
python -m pip install -r requirements.lock
pip install --no-deps -e .
make all       # download + verify data, tune, evaluate, quality gates, report
make test      # tests + core coverage
make notebooks # execute EDA and results notebooks
make quality   # lint + strict mypy + tests + coverage
make serve     # Streamlit dashboard
make api       # FastAPI service
```

For a faster iteration during development:

```bash
PYTHONPATH=src python -m recsys.cli run --skip-random --skip-cold-start
```

## API and CLI

```bash
curl http://localhost:8000/health
curl 'http://localhost:8000/recommend/1?k=10&model=ease'
PYTHONPATH=src python -m recsys.cli recommend --user 1 --k 10 --model ease
```

The API returns movie titles, scores, activity, cold-start status, and component ranks for hybrid explanations. The serving bundle excludes ZIP codes and held-out ratings.

## Repository map

```text
src/recsys/
  data/       schema, MovieLens loader, temporal/random splits
  features/   metadata-only content features
  models/     baselines, kNN, biased MF, EASE^R, content, hybrid
  evaluation/ metrics, common harness, bootstrap, Wilcoxon/Holm, bias
  tuning.py   validation-only hyperparameter search
  pipeline.py end-to-end artifact generation
  api.py      FastAPI inference service
app/          Streamlit explainable demo
tests/        contract, metric, model, statistics and service tests
notebooks/    executed EDA and results notebooks (run with `make notebooks`)
reports/      PDF/Markdown report, figures, tables, model card
.github/      CI workflow
LICENSE       MIT code license; see data/LICENSE.md for separate data terms
```

## Data, license and scope

- Real source: [GroupLens MovieLens-100k](https://grouplens.org/datasets/movielens/100k/).
- SHA-256: `50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229`.
- Citation: Harper & Konstan (2015), *The MovieLens Datasets: History and Context*, ACM TiiS.
- **MovieLens data is non-commercial with attribution; [MIT applies to code only](LICENSE).** See [data/LICENSE.md](data/LICENSE.md). Commercial US/Arab deployment requires licensed data and local validation.
- The dataset is not representative of current US or Arab users. Offline metrics are not a revenue guarantee; use an online A/B experiment.
- Ethical review covers descriptive group gaps, popularity/filter-bubble risk, aggregated demographics, and exclusion of ZIP codes from serving. These diagnostics are not a legal or causal fairness certification.

## Reproducibility and review

`make all` uses seed `42`, verifies the archive checksum, tunes only on train/validation, evaluates test once, and writes `reports/artifacts/metrics.json`, tables, figures, model card, and this report. See [claim evidence](reports/claim_evidence.csv), [self-assessment](reports/self_assessment.md), and [data provenance](data/README.md).

## Cite this project

If you use the code or report in an academic context, cite the MovieLens dataset and the relevant model papers listed in `reports/technical_report.pdf`.
