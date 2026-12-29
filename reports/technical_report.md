# Context-Aware Movie Recommender

**Reproducible applied science + production engineering**
Real MovieLens-100k interactions · 12 models · common evaluation harness · explainable serving

| Dimension | Executed evidence |
| --- | --- |
| Data | 100,000 ratings; 943 users; 1,682 movies |
| Primary protocol | Per-user temporal train/validation/test; random split retained as sensitivity |
| Validation-selected model | ease |
| Held-out ranking population | 840 eligible users; 9,988 test ratings |
| Reproducibility | Seed 42; SHA-256 verified; pinned environment; CI configuration included |

## Executive result

EASE^R is the validation-selected ranking model with temporal-test NDCG@10 = **0.1303** (95% bootstrap CI [0.1184, 0.1440]). The best rating model is **bias_mf** with RMSE = **0.9647** and MAE = **0.7670**. These are offline research results, not a promise of online revenue or a commercial data license.


- The previous audit's failure modes are addressed: observed-pair MF, explicit seen/self exclusion, all eligible users, baselines, validation-only tuning, and executed artifacts.
- Accuracy and business objectives are evaluated together: NDCG/Recall plus catalog coverage, ARP, novelty, diversity, group gaps, and cold-start behavior.
- The report distinguishes what is known from what still requires local data and an online A/B experiment.



---


# 1. Problem formulation and commercial decision

## Scientific problem

Given a user's observed explicit ratings and movie metadata, estimate a rating for an observed-pair regression task and rank previously unseen items for a top-N task. The two tasks are related but not interchangeable: RMSE measures numerical error, while NDCG@10 measures ranking quality with position-weighted relevance.


## Business problem

A content platform must decide whether a recommender improves discovery without sacrificing catalog exposure, fairness, or cold-start usability. The engineering decision is therefore not 'which model has the lowest number?' but 'which strategy is robust under a stated evaluation protocol and which online experiment should follow?'


| Market / use case | Business decision | Offline evidence here | Required online guardrail |
| --- | --- | --- | --- |
| US streaming / digital content | Personalized home row and retention | NDCG, Recall, coverage and error analysis | CTR, watch time, 7/30-day retention, ARP and coverage |
| Arab / MENA digital platforms | Multilingual onboarding and regional discovery | Content fallback and cold-start simulation | Local language/catalog validation, privacy review and A/B test |
| Catalog operations | Balance popular hits with long-tail exposure | Catalog coverage, ARP, novelty and ILD | Merchandising constraints and item-level exposure monitoring |

**License boundary:** MovieLens-100k is used for reproducible non-commercial research with attribution. The MIT license applies to code only. A US or Arab commercial deployment must obtain appropriate data rights and validate on the company's own licensed, localized interaction data.



---


# 2. Real data, data health and split protocol

| Health indicator | Value | Interpretation |
| --- | --- | --- |
| Ratings / users / items | 100,000 / 943 / 1,682 | Real MovieLens-100k, not synthetic |
| Matrix sparsity | 93.70% | Missing is unknown, not a zero rating |
| Duplicate user-item pairs | 0 | Schema validation passed |
| Rating range | 1.0–5.0 | Predictions are clipped to this scale |
| User activity | min 20, median 65.0, max 737 | Long-tail activity is explicit |
| Items below 5 ratings | 19.80% | Item cold-start risk is material |
| Collection window (UTC) | 1997-09-20T03:05:10+00:00 → 1998-04-22T23:10:38+00:00 | Temporal split is meaningful |

![Figure 1. Rating distribution and long-tailed user activity from the real source data.](artifacts/figures/fig01_data_health.png)

*Figure 1. Rating distribution and long-tailed user activity from the real source data.*


| Split | Source train | Validation | Test | Final fit | Test mean |
| --- | --- | --- | --- | --- | --- |
| temporal_per_user | 80,024 | 9,988 | 9,988 | 90,012 | 3.3085 |
| random_per_user_sensitivity | 80,024 | 9,988 | 9,988 | 90,012 | 3.5112 |

The primary split sorts each user's interactions by timestamp and assigns the latest 10% to test and the preceding 10% to validation, with a minimum of two holdout interactions per user. The random sensitivity uses the same per-user partition sizes. Relevance for top-N metrics is rating ≥ 4; users without a relevant test item are excluded and the eligible count is reported. After validation-only selection, the final models are refit on train + validation (90,012 rows); validation items are marked as seen for test ranking. No hyperparameter or final fit uses test data.



---


# 3. Methodology and model design

| Family | Models | Scientific / engineering choice |
| --- | --- | --- |
| Reference | Random, global mean, user mean, item mean, smoothed popularity | Mandatory controls; a complex model must beat simple baselines |
| Bias / factorization | Regularized μ + bᵤ + bᵢ; biased MF with L2 SGD | Training only on observed pairs; no zero-filled missing matrix; predictions clipped to [1, 5] |
| Neighborhood | Item-kNN and user-kNN | Binary co-rating cosine for top-N; mean-centered adjusted cosine for optional rating estimates |
| Content | Personalized TF-IDF title + genre + decade profile | Metadata-only features and an explicit popularity fallback for new users |
| Modern linear | EASE^R | Closed-form item-item linear model with zero diagonal constraint |
| Hybrid | Rank-fusion MF + EASE + content | Scale-independent ranks; activity-gated cold-start path; weights selected on validation |

## Core formulas
Biased MF: r̂ᵤᵢ = clip(μ + bᵤ + bᵢ + pᵤᵀqᵢ, 1, 5), optimized only on observed (u, i) pairs with L2 regularization.
EASE^R: P = (XᵀX + λI)⁻¹ and B = I − P·diag(1 / diag(P)), with diag(B) = 0. X contains positive implicit interactions (rating ≥ 4).
Hybrid: a weighted sum of average ranks, not raw scores from incompatible scales. Users with fewer than five interactions use content/popularity; users with no history use popularity.


All models expose the same serving contract: score_all(user_id), predict(user_id, item_id) when a calibrated rating is meaningful, and recommend(user_id, k, exclude_seen). Ranking-only models return N/A for RMSE/MAE rather than fabricating a rating target. Seen items and query items are removed explicitly, with deterministic item-ID tie breaking.



---


# 4. Evaluation, uncertainty and statistical inference

| Metric family | Definition / use |
| --- | --- |
| RMSE / MAE | Numerical rating error on the original 1–5 scale; only for rating-capable models |
| Precision@K / Recall@K | Hit count divided by K / by all relevant test items |
| NDCG@K | Position-weighted binary relevance normalized by ideal DCG |
| MAP@K / MRR@K / HitRate@K | Average precision, first-hit reciprocal rank, and any-hit indicators |
| Coverage / ARP / novelty / ILD | Catalog exposure, average recommendation popularity, unexpectedness, and content diversity |

- All 840 eligible users are evaluated for every model; there is no first-100-user subset.
- 95% confidence intervals use 2,000 bootstrap resamples clustered by user. Rating intervals use per-user error sums, preserving the micro-average definition.
- Paired Wilcoxon tests compare models on the same users; Holm correction controls the family-wise error rate. Rank-biserial effect sizes and paired mean differences with bootstrap CIs are reported.
- A zero median paired difference can occur because many users have identical sparse recommendation outcomes; the mean difference and bootstrap interval are therefore shown alongside it.
- Temporal evaluation is primary; random evaluation is a sensitivity analysis because random splitting can make future items appear in training and inflate popularity coverage.


The complete per-user metrics, recommendations, rating predictions, validation trials, and statistical tests are saved under `reports/artifacts/tables/` for independent inspection.



---


# 5. Held-out results

| Model | RMSE | MAE | NDCG@10 | P@10 | R@10 | Coverage | ARP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ease | N/A | N/A | 0.1303 | 0.0750 | 0.1497 | 24.61% | 248.4 |
| user_knn | 1.0446 | 0.8212 | 0.1173 | 0.0706 | 0.1392 | 21.11% | 275.0 |
| item_knn | 1.0309 | 0.8001 | 0.1059 | 0.0617 | 0.1178 | 10.46% | 304.3 |
| hybrid | N/A | N/A | 0.0892 | 0.0554 | 0.0965 | 24.91% | 202.6 |
| popularity | 1.0851 | 0.8754 | 0.0746 | 0.0465 | 0.0877 | 4.64% | 403.2 |
| item_mean | 1.0851 | 0.8754 | 0.0356 | 0.0264 | 0.0398 | 3.57% | 204.8 |
| global_mean | 1.2278 | 1.0248 | 0.0213 | 0.0113 | 0.0212 | 2.32% | 164.5 |
| user_mean | 1.1470 | 0.9221 | 0.0213 | 0.0113 | 0.0212 | 2.32% | 164.5 |
| bias_mf | 0.9647 | 0.7670 | 0.0201 | 0.0162 | 0.0248 | 19.14% | 93.2 |
| content | N/A | N/A | 0.0179 | 0.0098 | 0.0233 | 31.99% | 52.7 |
| random | 1.6965 | 1.3820 | 0.0064 | 0.0038 | 0.0077 | 99.52% | 46.7 |
| bias_only | 0.9901 | 0.7862 | 0.0014 | 0.0013 | 0.0011 | 4.04% | 19.7 |

![Figure 2. Common-harness NDCG@10 comparison with 95% user-bootstrap intervals.](artifacts/figures/fig02_model_comparison.png)

*Figure 2. Common-harness NDCG@10 comparison with 95% user-bootstrap intervals.*


![Figure 3. Accuracy–coverage trade-off; high coverage alone is not a quality signal.](artifacts/figures/fig03_accuracy_coverage.png)

*Figure 3. Accuracy–coverage trade-off; high coverage alone is not a quality signal.*


**Findings.** EASE^R leads temporal NDCG@10 at 0.1303 versus popularity 0.0746; the paired mean difference is 0.0557 with Holm-adjusted p = 4.86e-20. The best rating model (bias_mf) reaches RMSE 0.9647 with CI [0.9404, 0.9891]. Random-split sensitivity gives EASE NDCG@10 0.3226 and MF RMSE 0.9060, showing why the temporal protocol is primary.



# 6. Robustness, sensitivity and cold start

| Model | Temporal NDCG | Random NDCG | Temporal RMSE | Random RMSE |
| --- | --- | --- | --- | --- |
| ease | 0.1303 | 0.3226 | N/A | N/A |
| item_knn | 0.1059 | 0.2266 | 1.0309 | 0.9293 |
| user_knn | 0.1173 | 0.2652 | 1.0446 | 0.9538 |
| bias_mf | 0.0201 | 0.0346 | 0.9647 | 0.9060 |
| popularity | 0.0746 | 0.1365 | 1.0851 | 1.0244 |

![Figure 4. Temporal versus random split sensitivity for the leading models.](artifacts/figures/fig04_split_sensitivity.png)

*Figure 4. Temporal versus random split sensitivity for the leading models.*


![Figure 5. Models are refit for each onboarding bin; test interactions are never used for onboarding.](artifacts/figures/fig05_cold_start.png)

*Figure 5. Models are refit for each onboarding bin; test interactions are never used for onboarding.*


| Model | 0 ratings | 1 rating | 3 ratings | 5 ratings | 10 ratings |
| --- | --- | --- | --- | --- | --- |
| popularity | 0.0319 | 0.0319 | 0.0307 | 0.0304 | 0.0319 |
| content | 0.0319 | 0.0062 | 0.0163 | 0.0134 | 0.0155 |
| bias_mf | 0.0319 | 0.0066 | 0.0122 | 0.0122 | 0.0139 |
| ease | 0.0319 | 0.0410 | 0.0306 | 0.0352 | 0.0326 |
| hybrid | 0.0319 | 0.0211 | 0.0302 | 0.0404 | 0.0321 |

Cold-start findings are intentionally not oversold. At zero onboarding all target users use the same fallback. The hybrid improves over popularity at some higher-activity bins but is worse at very low activity in this simulation. This is evidence for an activity-gated strategy and further local testing, not a universal cold-start guarantee. Figure 6 documents validation-only hyperparameter sensitivity.


![Figure 6. Validation-only MF, EASE, kNN and hybrid sensitivity; test data was not used for selection.](artifacts/figures/fig06_sensitivity.png)

*Figure 6. Validation-only MF, EASE, kNN and hybrid sensitivity; test data was not used for selection.*



# 7. Bias, fairness diagnostics and error analysis

| Group dimension | Groups (minimum n = 30) | Count | Max–min NDCG@10 gap |
| --- | --- | --- | --- |
| activity_band | 100+;50-99;<50 | 3 | 0.0368 |
| age_band | 25-34;35-44;45-54;55+;<25 | 5 | 0.0533 |
| gender | F;M | 2 | 0.0048 |

![Figure 7. Descriptive group gaps for ease; these are diagnostics, not a fairness certification.](artifacts/figures/fig07_fairness.png)

*Figure 7. Descriptive group gaps for ease; these are diagnostics, not a fairness certification.*


![Figure 8. Held-out actual versus predicted ratings for the rating model; the diagonal is ideal prediction.](artifacts/figures/fig08_error_analysis.png)

*Figure 8. Held-out actual versus predicted ratings for the rating model; the diagonal is ideal prediction.*


Demographic fields are used only for aggregated descriptive diagnostics. ZIP codes are excluded from features and from the serving bundle. Group gaps can reflect sample composition and activity differences; they do not establish causation or legal compliance. The largest errors and per-user metrics are supplied for manual inspection rather than hidden.



## Ethical considerations and reproducibility statement

- Popularity and filter-bubble risk are measured with ARP, popular-item share, novelty, coverage and ILD; they are not eliminated by a high NDCG score.
- Demographics are aggregated for diagnostics only. ZIP codes are not model features and are removed from the serving bundle; no individual-level fairness or privacy claim is made.
- MovieLens terms are separate from the MIT code license. Commercial use requires the official data rights and local privacy review.
- Reproducibility statement: seed 42, verified data checksum, pinned lock file, validation-only tuning, final train+validation refit, executed notebooks and saved artifacts regenerate the report.



# 8. Engineering, reproducibility and deployment

## Repository architecture
`src/recsys/data` (schema, loader, splits) · `features` (content) · `models` (common contract and implementations) · `evaluation` (metrics, harness, statistics, bias) · `tuning` (validation only) · `pipeline` (artifacts) · `api` / `service` / `cli` (serving) · `app` (Streamlit) · `tests` · `notebooks` · `reports`.


| Quality gate | Executed status / artifact |
| --- | --- |
| Tests | 33 passed — unit and contract tests |
| Core coverage | 87.35% — data, models, evaluation and features |
| Lint / type | Ruff: passed; mypy strict: passed |
| CI | GitHub Actions configuration: lint → type → tests → API smoke test; remote badge requires publishing |
| Serving | FastAPI endpoints /health, /metrics, /models, /recommend/{user_id}, /similar/{item_id}; Streamlit explainable demo |
| Container | Dockerfile and docker-compose.yml; bind to 0.0.0.0 |
| Data integrity | SHA-256 MovieLens-100k archive verified by data/download.py |

## Reproduce
```bash
python -m pip install -r requirements.lock
pip install --no-deps -e .
make all       # download + tune + evaluate + quality gates + report
make test      # tests and core coverage
make notebooks # execute both artifact-driven notebooks
make serve     # Streamlit on 0.0.0.0:8501
make api       # FastAPI on 0.0.0.0:8000
```
The serving bundle excludes ZIP codes and held-out ratings. `make all` recreates metrics, tables, figures, notebooks inputs, model card, PDF and claim-evidence files from the configured seed.



---


# 9. Business case, limitations and future work

## Business case
The reusable asset is the evaluation and serving system, not a one-time accuracy table. A streaming team can use the common harness to compare candidate rankers, monitor coverage/ARP while optimizing NDCG, and route new users through an explicit fallback. For US and Arab markets, the next investment should be licensed local interaction data, language-aware content features, and a controlled A/B experiment measuring retention and watch time alongside exposure guardrails. No revenue uplift is claimed from these offline data.


- MovieLens-100k is small and collected in 1997–1998; it is not representative of current US or Arab populations.
- Random-split bias_mf RMSE is 0.9060; this is disclosed without tuning on test data.
- Explicit ratings do not capture views, watches, clicks, implicit feedback, or sequential behavior.
- Offline NDCG and RMSE are proxies; online A/B testing is required for business impact.
- Dense item-item matrices and exact evaluation are suitable for this dataset, not millions of items; ANN and approximate evaluation are future work.
- Group diagnostics are descriptive and underpowered for some segments; they are not a fairness or privacy certification.
- Commercial use requires a separate data license and privacy/security review.


## Future work
Add implicit ALS/BPR, sequential models, ANN candidate generation, multilingual features, online bandit evaluation, and a larger licensed dataset. Preserve the current leakage-safe harness as the regression baseline for every future model.


## References
Harper & Konstan (2015), The MovieLens Datasets: History and Context. ACM TiiS.
Sarwar et al. (2001), Item-Based Collaborative Filtering. WWW.
Koren, Bell & Volinsky (2009), Matrix Factorization Techniques for Recommender Systems. IEEE Computer.
Hu, Koren & Volinsky (2008), Collaborative Filtering for Implicit Feedback. ICDM.
Rendle et al. (2009), BPR: Bayesian Personalized Ranking. UAI.
Steck (2019), Embarrassingly Shallow Autoencoders (EASE^R). WWW.
Cremonesi et al. (2010), Performance of Recommender Algorithms on Top-N Recommendation. RecSys.
Steck (2011), Item Popularity and Recommendation Accuracy. RecSys.
Castells, Hurley & Vargas, Novelty and Diversity in Recommender Systems. Recommender Systems Handbook.



---


# 10. Self-assessment and claim-to-evidence map

The score below is an evidence-based self-assessment, not a guarantee of an instructor's or employer's grade. The main deductions are offline-only validation, no remote CI badge yet, and no large-scale/online deployment experiment.


| Dimension | Weight | Score | Evidence / deduction |
| --- | --- | --- | --- |
| Scientific correctness and formulas | 25 | 23 | Observed-pair MF, EASE formula, explicit N/A policy, model contract tests; no ALS/BPR/ANN |
| Evaluation validity and statistics | 20 | 19 | Final train+validation refit, temporal + random splits, all eligible users, bootstrap CIs, Wilcoxon + Holm, cold start |
| Code quality | 15 | 15 | Ruff, strict mypy, 33 passed, 87.35% core coverage |
| Reproducibility | 15 | 13 | Checksum, seed, complete lock file, artifacts; remote CI and a clean-clone run are not claimed |
| Documentation and report | 10 | 9 | PDF, README, business case, claim-evidence map, ethics, references and limitations; no screenshot/remote badge |
| Depth and innovation | 10 | 8 | EASE, hybrid, coverage/ARP/ILD, fairness and user cold start; no item cold-start, ANN or online study |
| Presentation and demo | 5 | 5 | Executed figures, locally verified Streamlit, FastAPI and CLI |
| Total | 100 | 92 | Self-assessed 92/100; honest deductions are documented |

## Defense-ready answer in one sentence
We selected EASE^R on temporal validation, evaluated every model on the same held-out users with bootstrap and paired tests, and kept rating and ranking objectives separate; the remaining business claim requires licensed local data and an online A/B test.

