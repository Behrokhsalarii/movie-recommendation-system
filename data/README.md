# Data provenance and license

This portfolio uses the **real MovieLens-100k** dataset, not synthetic ratings.

- Source: GroupLens Research, <https://grouplens.org/datasets/movielens/100k/>
- Archive: <https://files.grouplens.org/datasets/movielens/ml-100k.zip>
- SHA-256: `50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229`
- Citation: Harper, F. M., & Konstan, J. A. (2015). *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems, 5(4), Article 19.
- License: MovieLens data is distributed for **non-commercial research/use with attribution**. Read [data/LICENSE.md](LICENSE.md) and the current official terms before redistribution or commercial use. The [MIT license](../LICENSE) applies to code only, not to the dataset.

`python data/download.py` verifies the archive checksum before extraction. Raw archives are intentionally excluded from Git commits. The pipeline downloads them automatically when needed.

## Scope and fairness

The data contains 100,000 explicit ratings from 943 users and 1,682 movies collected in 1997–1998. It is useful for reproducible algorithm research, but it is **not a representative sample of current US or Arab users**, and it does not contain multilingual interaction data. Demographic fields are used only for aggregated, descriptive group diagnostics; ZIP codes are never model features. A commercial deployment must use appropriately licensed data and conduct local validation and an online experiment.
