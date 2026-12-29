from __future__ import annotations

from recsys.data.split import temporal_split
from recsys.evaluation.harness import evaluate_models
from recsys.evaluation.stats import bootstrap_ci, holm_adjust, paired_wilcoxon
from recsys.models.baselines import GlobalMeanRecommender, PopularityRecommender
from recsys.models.content import ContentRecommender
from recsys.models.linear import EASERecommender


def test_common_harness_evaluates_all_eligible_users(tiny_dataset) -> None:
    split = temporal_split(
        tiny_dataset.ratings,
        test_fraction=0.20,
        validation_fraction=0.20,
        min_train=2,
        min_holdout=1,
    )
    models = {
        "global": GlobalMeanRecommender().fit(split.train, tiny_dataset),
        "popularity": PopularityRecommender().fit(split.train, tiny_dataset),
        "content": ContentRecommender().fit(split.train, tiny_dataset),
        "ease": EASERecommender(regularization=2).fit(split.train, tiny_dataset),
    }
    result = evaluate_models(models, split, tiny_dataset, ks=(2, 4), relevance_threshold=4)
    assert set(result.summary["model"]) == set(models)
    assert result.per_user["user_id"].nunique() == result.summary["n_users_ranking"].iloc[0]
    assert (
        result.summary.loc[result.summary["model"] == "content", "rating_metrics_note"].iloc[0]
        == "not_applicable_ranking_only"
    )
    assert not result.recommendations.duplicated(["model", "user_id", "item_id"]).any()


def test_uncertainty_and_paired_statistics() -> None:
    low, high = bootstrap_ci([0.1, 0.2, 0.3, 0.4], n_boot=100, seed=1)
    assert low <= high
    assert holm_adjust([0.01, 0.04]) == [0.02, 0.04]
    frame = __import__("pandas").DataFrame(
        {
            "model": ["a"] * 4 + ["b"] * 4,
            "user_id": [1, 2, 3, 4] * 2,
            "k": [10] * 8,
            "ndcg@10": [0.1, 0.2, 0.3, 0.4, 0.2, 0.1, 0.4, 0.3],
        }
    )
    comparison = paired_wilcoxon(frame, "a", "b", n_boot=100)
    assert comparison["n_pairs"] == 4
    assert comparison["mean_difference_ci95_low"] <= comparison["mean_difference_ci95_high"]
