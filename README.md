# Movie Recommendation System

A comparative implementation of classical and modern recommendation techniques, built on an explicit user-item ratings dataset. The project walks through five recommendation strategies, from simple popularity ranking to hybrid latent-factor models, with a consistent evaluation framework across all of them.

## Overview

Recommendation systems are typically grouped into a few core paradigms, each with different trade-offs in personalization, cold-start handling, and scalability. This project implements and benchmarks:

- **Popularity-Based Recommender** — a non-personalized baseline ranking items by average rating with a minimum support threshold.
- **Content-Based Filtering** — TF-IDF vectorization over item metadata (genres) with cosine similarity to recommend items similar to a user's known preferences.
- **Collaborative Filtering (Neighborhood-Based)** — item-item and user-user similarity computed via cosine similarity on the ratings matrix.
- **Model-Based Collaborative Filtering (Matrix Factorization)** — latent factor decomposition using Truncated SVD to predict unseen ratings.
- **Hybrid Recommender** — a weighted blend of matrix-factorization scores and content-based similarity, designed to mitigate cold-start weaknesses of pure collaborative filtering.

## Project Structure

```
.
├── recommendation_system.ipynb   # Main notebook: EDA, models, evaluation
└── README.md
```

## Requirements

```
numpy
pandas
scipy
scikit-learn
matplotlib
seaborn
```

Install dependencies:

```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn
```

## Data Format

The notebook expects an explicit ratings dataset with the following structure, placed in a local `ml-100k/` directory:

| File      | Description                                                        |
|-----------|---------------------------------------------------------------------|
| `u.data`  | User-item ratings: `user_id`, `item_id`, `rating`, `timestamp`      |
| `u.item`  | Item metadata: `item_id`, `title`, and one-hot encoded genre flags  |
| `u.user`  | User demographics: `user_id`, `age`, `gender`, `occupation`, `zip`  |

Any dataset following this schema (tab/pipe-delimited, explicit 1–5 ratings) can be substituted with minimal changes to the loading cell.

## Methodology

### 1. Exploratory Data Analysis
Rating distribution, per-user activity, and matrix sparsity are examined before modeling to inform algorithm choice.

### 2. Train/Test Split
An 80/20 stratified split by user ensures every user is represented in both partitions.

### 3. Models
Each recommender exposes a simple function interface — `recommend(user_id, top_n)` or `recommend(item_id, top_n)` — returning ranked item titles with a relevance score.

### 4. Evaluation
- **RMSE / MAE** — rating prediction accuracy for model-based CF.
- **Precision@K / Recall@K** — ranking quality of top-N recommendations against held-out relevant items (rating ≥ 4).

## Results Summary

The notebook concludes with a comparison table across models on personalization capability, cold-start robustness, and predictive accuracy, followed by a discussion of trade-offs between the approaches.

## Usage

```bash
jupyter notebook recommendation_system.ipynb
```

Run all cells sequentially. The notebook is self-contained aside from the dataset files described above.

## License

This project is released under the MIT License.
