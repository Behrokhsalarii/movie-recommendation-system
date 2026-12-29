# Contributing

1. Create a feature branch and keep changes focused.
2. Run `make quality` (Ruff, strict mypy, tests and core coverage) and `make notebooks` before pushing.
3. Keep `requirements.lock` and the executed artifacts in sync with intentional dependency or protocol changes.
4. Do not tune hyperparameters on the test partition. Use train/validation only, then refit on train+validation for the one-time test evaluation.
5. Preserve the common `score_all` / `predict` / `recommend` contract and explicit cold-start fallbacks.
6. Update `CHANGELOG.md`, tests, and claim-evidence artifacts when behavior changes.

The project uses MIT for code. MovieLens data has separate non-commercial terms; do not redistribute it under the code license.
