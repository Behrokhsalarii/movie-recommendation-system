"""End-to-end reproducible training, evaluation, and artifact pipeline."""

from __future__ import annotations

import json
import platform
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from recsys.cold_start import run_cold_start_experiment
from recsys.config import Settings
from recsys.data.loader import data_health, load_movielens_100k
from recsys.data.schema import Dataset
from recsys.data.split import random_split, refit_on_train_validation, temporal_split
from recsys.evaluation.bias import add_beyond_accuracy_metrics, fairness_tables
from recsys.evaluation.harness import EvaluationResult, evaluate_models
from recsys.evaluation.stats import bootstrap_ci, bootstrap_rating_ci, holm_adjust, paired_wilcoxon
from recsys.tuning import build_models, tune_models


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(value), handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, na_rep="N/A")


def add_uncertainty(result: EvaluationResult, *, n_boot: int, seed: int) -> pd.DataFrame:
    """Add user-cluster bootstrap intervals to the model summary."""
    summary = result.summary.copy()
    for index, row in summary.iterrows():
        model_name = str(row["model"])
        if not result.rating_errors.empty:
            errors = result.rating_errors[result.rating_errors["model"] == model_name]
            if not errors.empty:
                intervals = bootstrap_rating_ci(errors, n_boot=n_boot, seed=seed)
                summary.loc[index, "rmse_ci95_low"] = intervals["rmse"][0]
                summary.loc[index, "rmse_ci95_high"] = intervals["rmse"][1]
                summary.loc[index, "mae_ci95_low"] = intervals["mae"][0]
                summary.loc[index, "mae_ci95_high"] = intervals["mae"][1]
        users = result.per_user[
            (result.per_user["model"] == model_name) & (result.per_user["k"] == 10)
        ]
        for metric in ("precision", "recall", "ndcg", "map", "mrr", "hit_rate"):
            column = f"{metric}@10"
            if column in users and not users.empty:
                low, high = bootstrap_ci(
                    users[column].to_numpy(dtype=float), n_boot=n_boot, seed=seed
                )
                summary.loc[index, f"{column}_ci95_low"] = low
                summary.loc[index, f"{column}_ci95_high"] = high
    return summary


def statistical_comparisons(result: EvaluationResult, reference_model: str) -> pd.DataFrame:
    """Paired comparisons against the validation-selected production model."""
    rows = []
    for model_name in result.summary["model"].astype(str):
        if model_name == reference_model:
            continue
        values = paired_wilcoxon(result.per_user, reference_model, model_name, metric="ndcg", k=10)
        rows.append(
            {
                "reference_model": reference_model,
                "comparison_model": model_name,
                "metric": "ndcg@10",
                **values,
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["p_value_holm"] = holm_adjust(frame["p_value"].astype(float).tolist())
        frame["difference_reference_minus_comparison"] = frame["mean_difference"]
    return frame


def _compact_split_result(result: EvaluationResult, split_name: str) -> pd.DataFrame:
    columns = [
        "model",
        "rmse",
        "mae",
        "precision@10",
        "recall@10",
        "ndcg@10",
        "hit_rate@10",
        "catalog_coverage@10",
        "arp@10",
    ]
    frame = result.summary.copy()
    frame["split"] = split_name
    selected = [column for column in columns if column in frame.columns]
    return frame[["split", *selected]]


def _sanitize_for_serving(dataset: Dataset, train: pd.DataFrame) -> Dataset:
    """Remove ZIP codes and held-out ratings from the deployable artifact."""
    return Dataset(
        ratings=train.copy(),
        movies=dataset.movies.copy(),
        users=dataset.users.drop(columns=["zip_code"]).copy(),
    )


def run_pipeline(
    settings: Settings,
    *,
    include_random: bool = True,
    include_cold_start: bool = True,
) -> dict[str, Any]:
    """Run the complete experiment and write all reproducible artifacts."""
    random.seed(settings.seed)
    np.random.seed(settings.seed)
    dataset = load_movielens_100k(settings.data_path("raw_dir") / "ml-100k")
    split_config = settings.raw.get("split", {})
    temporal = temporal_split(
        dataset.ratings,
        test_fraction=float(split_config.get("test_fraction", 0.10)),
        validation_fraction=float(split_config.get("validation_fraction", 0.10)),
        min_train=int(split_config.get("min_train", 5)),
        min_holdout=int(split_config.get("min_holdout", 2)),
    )
    sensitivity = (
        random_split(
            dataset.ratings,
            seed=settings.seed,
            test_fraction=float(split_config.get("test_fraction", 0.10)),
            validation_fraction=float(split_config.get("validation_fraction", 0.10)),
            min_train=int(split_config.get("min_train", 5)),
            min_holdout=int(split_config.get("min_holdout", 2)),
        )
        if include_random
        else None
    )
    params, trials, tuning_metadata = tune_models(settings, temporal, dataset)
    # Validation is used for selection only. Once selection is complete, refit on
    # train + validation and evaluate the untouched test partition exactly once.
    temporal_final = refit_on_train_validation(temporal)
    tuning_metadata["final_refit"] = "train + validation; test excluded"
    tuning_metadata["final_train_rows"] = int(len(temporal_final.train))
    models = build_models(settings, temporal_final.train, dataset, params)
    evaluation = evaluate_models(
        models,
        temporal_final,
        dataset,
        ks=tuple(int(k) for k in settings.raw.get("evaluation", {}).get("ks", [5, 10, 20])),
        relevance_threshold=float(split_config.get("relevance_threshold", 4.0)),
    )
    evaluation.summary = add_beyond_accuracy_metrics(
        evaluation.summary, evaluation.recommendations, temporal_final.train, dataset
    )
    evaluation.summary = add_uncertainty(
        evaluation,
        n_boot=int(settings.raw.get("evaluation", {}).get("bootstrap_samples", 2000)),
        seed=int(settings.raw.get("evaluation", {}).get("bootstrap_seed", settings.seed)),
    )
    reference_model = str(tuning_metadata["production_model_by_validation"])
    tests = statistical_comparisons(evaluation, reference_model)
    fairness_detail, fairness_summary = fairness_tables(
        evaluation.per_user,
        min_group_size=int(settings.raw.get("evaluation", {}).get("min_group_size", 30)),
    )

    split_frames = [_compact_split_result(evaluation, temporal.name)]
    random_evaluation = None
    if sensitivity is not None:
        random_final = refit_on_train_validation(sensitivity)
        random_models = build_models(settings, random_final.train, dataset, params)
        random_evaluation = evaluate_models(
            random_models,
            random_final,
            dataset,
            ks=tuple(int(k) for k in settings.raw.get("evaluation", {}).get("ks", [5, 10, 20])),
            relevance_threshold=float(split_config.get("relevance_threshold", 4.0)),
        )
        random_evaluation.summary = add_beyond_accuracy_metrics(
            random_evaluation.summary,
            random_evaluation.recommendations,
            random_final.train,
            dataset,
        )
        split_frames.append(_compact_split_result(random_evaluation, sensitivity.name))
    split_comparison = pd.concat(split_frames, ignore_index=True)

    cold_start = pd.DataFrame()
    cold_start_targets = pd.DataFrame()
    if include_cold_start:
        cold_start, cold_start_targets = run_cold_start_experiment(
            settings, dataset, temporal, params
        )

    # Error analysis uses only artifacts from the held-out evaluation.
    rating_model = (
        "bias_mf"
        if not evaluation.rating_predictions.empty
        and (evaluation.rating_predictions["model"] == "bias_mf").any()
        else (
            evaluation.rating_predictions["model"].iloc[0]
            if not evaluation.rating_predictions.empty
            else ""
        )
    )
    if rating_model and not evaluation.rating_predictions.empty:
        errors = evaluation.rating_predictions[
            evaluation.rating_predictions["model"] == rating_model
        ].copy()
        errors["absolute_error"] = (errors["actual"] - errors["predicted"]).abs()
        error_analysis = errors.nlargest(100, "absolute_error").copy()
        error_analysis = error_analysis.merge(
            dataset.movies[["movie_id", "title"]].rename(columns={"movie_id": "item_id"}),
            on="item_id",
            how="left",
        )
    else:
        error_analysis = pd.DataFrame()

    tables = settings.path("tables")
    figures = settings.path("figures")
    models_dir = settings.path("models")
    for directory in (tables, figures, models_dir):
        directory.mkdir(parents=True, exist_ok=True)
    health = data_health(dataset)
    temporal_summary = temporal.summary()
    temporal_summary["final_fit_rows"] = int(len(temporal_final.train))
    random_summary = sensitivity.summary() if sensitivity else None
    if random_summary is not None:
        random_summary["final_fit_rows"] = int(len(random_final.train))
    write_json(settings.path("artifacts") / "data_health.json", health)
    write_json(
        settings.path("artifacts") / "split_summary.json", [temporal_summary, random_summary]
    )
    write_csv(trials, tables / "validation_trials.csv")
    write_csv(evaluation.summary, tables / "model_metrics.csv")
    write_csv(evaluation.by_k, tables / "metrics_by_k.csv")
    write_csv(evaluation.per_user, tables / "per_user_metrics.csv")
    write_csv(evaluation.recommendations, tables / "recommendations.csv")
    write_csv(evaluation.rating_predictions, tables / "rating_predictions.csv")
    write_csv(tests, tables / "statistical_tests.csv")
    write_csv(fairness_detail, tables / "fairness_by_group.csv")
    write_csv(fairness_summary, tables / "fairness_summary.csv")
    write_csv(split_comparison, tables / "split_comparison.csv")
    write_csv(cold_start, tables / "cold_start.csv")
    write_csv(cold_start_targets, tables / "cold_start_target_users.csv")
    write_csv(error_analysis, tables / "error_analysis.csv")
    write_json(models_dir / "best_params.json", params)

    summary_records = evaluation.summary.to_dict("records")
    metrics_payload = {
        "protocol": tuning_metadata,
        "data": health,
        "temporal_split": temporal_summary,
        "random_split": random_summary,
        "refit_protocol": "validation used for selection, then train + validation refit; test excluded",
        "models": summary_records,
        "statistical_tests": tests.to_dict("records"),
        "fairness_summary": fairness_summary.to_dict("records"),
        "cold_start": cold_start.to_dict("records"),
        "rating_metrics_note": "RMSE/MAE are null only for ranking-only models; see rating_metrics_note.",
    }
    write_json(settings.path("artifacts") / "metrics.json", metrics_payload)
    run_metadata = {
        "created_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed": settings.seed,
        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "data_sha256": settings.raw["data"]["sha256"],
        "production_model_by_validation": reference_model,
        "source_train_rows": int(len(temporal.train)),
        "validation_rows_included_in_final_refit": int(len(temporal.validation)),
        "final_train_rows": int(len(temporal_final.train)),
        "n_models": int(len(models)),
        "n_test_users": int(temporal.test["user_id"].nunique()),
        "n_test_ratings": int(len(temporal.test)),
    }
    write_json(settings.path("artifacts") / "run_metadata.json", run_metadata)

    safe_dataset = _sanitize_for_serving(dataset, temporal_final.train)
    for model in models.values():
        model.dataset = safe_dataset
    bundle = {
        "models": models,
        "dataset": safe_dataset,
        "production_model": reference_model,
        "params": params,
        "metrics": evaluation.summary.to_dict("records"),
        "config": settings.raw,
    }
    joblib.dump(bundle, models_dir / "model_bundle.joblib", compress=3)
    write_json(
        models_dir / "model_card.json",
        {
            "production_model": reference_model,
            "training_rows": int(len(temporal_final.train)),
            "source_train_rows": int(len(temporal.train)),
            "validation_rows_included_in_final_refit": int(len(temporal.validation)),
            "test_rows_excluded_from_bundle": int(len(temporal.test)),
            "zip_codes_included": False,
            "data_license": "MovieLens-100k: non-commercial research/use with attribution; see data/README.md",
            "models": sorted(models),
        },
    )

    # Figures are generated from the saved tables, not from hand-entered values.
    from recsys.report.figures import generate_figures

    generate_figures(
        settings,
        health=health,
        summary=evaluation.summary,
        split_comparison=split_comparison,
        cold_start=cold_start,
        fairness=fairness_summary,
    )
    return {
        "dataset": dataset,
        "temporal_split": temporal,
        "temporal_final_split": temporal_final,
        "sensitivity_split": sensitivity,
        "models": models,
        "evaluation": evaluation,
        "random_evaluation": random_evaluation,
        "summary": evaluation.summary,
        "split_comparison": split_comparison,
        "cold_start": cold_start,
        "fairness": fairness_summary,
        "tests": tests,
        "params": params,
        "tuning_metadata": tuning_metadata,
        "error_analysis": error_analysis,
        "run_metadata": run_metadata,
    }
