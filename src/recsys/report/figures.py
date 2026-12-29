"""Generate report figures directly from executed experiment artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/recsys-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from recsys.config import Settings
from recsys.data.loader import load_movielens_100k

COLORS = ["#2457A7", "#18A999", "#F4A261", "#E76F51", "#6D597A", "#457B9D"]


def _save(fig: Figure, directory: Path, name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_figures(
    settings: Settings,
    *,
    health: dict[str, Any],
    summary: pd.DataFrame,
    split_comparison: pd.DataFrame,
    cold_start: pd.DataFrame,
    fairness: pd.DataFrame,
) -> None:
    """Write numbered PNG figures used by the technical report."""
    directory = settings.path("figures")
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.2,
        }
    )

    dataset = load_movielens_100k(settings.data_path("raw_dir") / "ml-100k")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    distribution = pd.Series(health["rating_distribution"]).sort_index()
    axes[0].bar(distribution.index, distribution.values, color=COLORS[0])
    axes[0].set(title="Rating distribution", xlabel="Rating", ylabel="Interactions")
    activity = dataset.ratings.groupby("user_id").size()
    axes[1].hist(np.log1p(activity), bins=30, color=COLORS[1], edgecolor="white")
    axes[1].set(
        title="User activity is long-tailed",
        xlabel="log(1 + training/source ratings per user)",
        ylabel="Users",
    )
    fig.suptitle("Figure 1. Real MovieLens-100k data health", fontweight="bold")
    fig.tight_layout()
    _save(fig, directory, "fig01_data_health.png")

    plot_data = summary.sort_values("ndcg@10", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(plot_data))
    values = plot_data["ndcg@10"].to_numpy(dtype=float)
    low = plot_data.get("ndcg@10_ci95_low", pd.Series(np.nan, index=plot_data.index)).to_numpy(
        dtype=float
    )
    high = plot_data.get("ndcg@10_ci95_high", pd.Series(np.nan, index=plot_data.index)).to_numpy(
        dtype=float
    )
    errors = np.vstack(
        [np.nan_to_num(values - low, nan=0.0), np.nan_to_num(high - values, nan=0.0)]
    )
    ax.barh(y, values, color=COLORS[0], alpha=0.9)
    ax.errorbar(values, y, xerr=errors, fmt="none", ecolor="#222222", capsize=3, linewidth=1)
    ax.set_yticks(y, plot_data["model"])
    ax.set(
        xlabel="NDCG@10 (higher is better; 95% bootstrap CI)",
        title="Figure 2. Common-harness ranking comparison",
    )
    fig.tight_layout()
    _save(fig, directory, "fig02_model_comparison.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, row in summary.iterrows():
        ax.scatter(row["catalog_coverage@10"], row["ndcg@10"], s=55, color=COLORS[i % len(COLORS)])
        ax.annotate(
            str(row["model"]),
            (row["catalog_coverage@10"], row["ndcg@10"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set(
        xlabel="Catalog coverage@10",
        ylabel="NDCG@10",
        title="Figure 3. Accuracy–coverage trade-off",
    )
    fig.tight_layout()
    _save(fig, directory, "fig03_accuracy_coverage.png")

    if not split_comparison.empty and split_comparison["split"].nunique() > 1:
        temporal_name = split_comparison["split"].iloc[0]
        top_models = (
            split_comparison[split_comparison["split"] == temporal_name]
            .nlargest(6, "ndcg@10")["model"]
            .tolist()
        )
        subset = split_comparison[split_comparison["model"].isin(top_models)]
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(top_models))
        width = 0.36
        for offset, split_name in enumerate(subset["split"].unique()):
            values = [
                float(
                    subset[(subset["model"] == model) & (subset["split"] == split_name)][
                        "ndcg@10"
                    ].iloc[0]
                )
                for model in top_models
            ]
            ax.bar(
                x + (offset - 0.5) * width, values, width, label=split_name, color=COLORS[offset]
            )
        ax.set_xticks(x, top_models, rotation=25, ha="right")
        ax.set(ylabel="NDCG@10", title="Figure 4. Temporal vs random split sensitivity")
        ax.legend()
        fig.tight_layout()
        _save(fig, directory, "fig04_split_sensitivity.png")

    if not cold_start.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        for i, model in enumerate(cold_start["model"].unique()):
            subset = cold_start[cold_start["model"] == model].sort_values("onboarding_ratings")
            ax.plot(
                subset["onboarding_ratings"],
                subset["ndcg@10"],
                marker="o",
                label=model,
                color=COLORS[i % len(COLORS)],
            )
        ax.set(
            xlabel="Onboarding ratings available to target user",
            ylabel="NDCG@10",
            title="Figure 5. Refitted cold-start simulation",
            xticks=sorted(cold_start["onboarding_ratings"].unique()),
        )
        ax.legend(fontsize=8)
        fig.tight_layout()
        _save(fig, directory, "fig05_cold_start.png")

    trials_path = settings.path("tables") / "validation_trials.csv"
    if trials_path.exists():
        trials = pd.read_csv(trials_path)
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        mf = trials[trials["model"] == "bias_mf"].copy()
        if not mf.empty:
            mf["params"] = mf["params_json"].map(json.loads)
            mf["factors"] = mf["params"].map(lambda p: p["n_factors"])
            mf["regularization"] = mf["params"].map(lambda p: p["regularization"])
            for reg, group in mf.groupby("regularization"):
                group = group.sort_values("factors")
                axes[0, 0].plot(group["factors"], group["rmse"], marker="o", label=f"reg={reg}")
            axes[0, 0].set(
                xlabel="Latent factors", ylabel="Validation RMSE", title="MF sensitivity"
            )
            axes[0, 0].legend(fontsize=8)
        ease = trials[trials["model"] == "ease"].copy()
        if not ease.empty:
            ease["params"] = ease["params_json"].map(json.loads)
            ease["lambda"] = ease["params"].map(lambda p: p["regularization"])
            ease = ease.sort_values("lambda")
            axes[0, 1].plot(ease["lambda"], ease["ndcg@10"], marker="o", color=COLORS[1])
            axes[0, 1].set(
                xlabel="EASE regularization lambda",
                ylabel="Validation NDCG@10",
                title="EASE sensitivity",
                xscale="log",
            )
        knn = trials[trials["model"].isin(["item_knn", "user_knn"])].copy()
        if not knn.empty:
            knn["params"] = knn["params_json"].map(json.loads)
            knn["neighbors"] = knn["params"].map(lambda p: p["neighbors"])
            knn["shrinkage"] = knn["params"].map(lambda p: p["shrinkage"])
            for (model_name, shrinkage), group in knn.groupby(["model", "shrinkage"]):
                group = group.sort_values("neighbors")
                axes[1, 0].plot(
                    group["neighbors"],
                    group["ndcg@10"],
                    marker="o",
                    label=f"{model_name}, shrink={shrinkage:g}",
                )
            axes[1, 0].set(xlabel="Neighbors", ylabel="Validation NDCG@10", title="kNN sensitivity")
            axes[1, 0].legend(fontsize=7)
        hybrid = trials[trials["model"] == "hybrid"].copy()
        if not hybrid.empty:
            hybrid["params"] = hybrid["params_json"].map(json.loads)
            hybrid["content_weight"] = hybrid["params"].map(lambda p: p["content_weight"])
            hybrid["ease_weight"] = hybrid["params"].map(lambda p: p["ease_weight"])
            for ease_weight, group in hybrid.groupby("ease_weight"):
                group = group.sort_values("content_weight")
                axes[1, 1].plot(
                    group["content_weight"],
                    group["ndcg@10"],
                    marker="o",
                    label=f"ease={ease_weight:g}",
                )
            axes[1, 1].set(
                xlabel="Content weight",
                ylabel="Validation NDCG@10",
                title="Hybrid rank-fusion sensitivity",
            )
            axes[1, 1].legend(fontsize=8)
        fig.suptitle("Figure 6. Validation-only hyperparameter sensitivity", fontweight="bold")
        fig.tight_layout()
        _save(fig, directory, "fig06_sensitivity.png")

    if not fairness.empty:
        metadata_path = settings.path("artifacts") / "run_metadata.json"
        production = "bias_mf"
        if metadata_path.exists():
            production = json.loads(metadata_path.read_text(encoding="utf-8"))[
                "production_model_by_validation"
            ]
        subset = fairness[fairness["model"] == production]
        if not subset.empty:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.bar(subset["group_type"], subset["max_min_gap"], color=COLORS[2])
            ax.set(
                ylabel="Max–min group NDCG@10 gap",
                title=f"Figure 7. Descriptive group gaps — {production}",
            )
            fig.tight_layout()
            _save(fig, directory, "fig07_fairness.png")

    error_path = settings.path("tables") / "error_analysis.csv"
    if error_path.exists() and error_path.stat().st_size > 20:
        errors = pd.read_csv(error_path)
        if not errors.empty:
            fig, ax = plt.subplots(figsize=(6, 6))
            scatter = ax.scatter(
                errors["actual"],
                errors["predicted"],
                c=errors["absolute_error"],
                cmap="viridis",
                alpha=0.65,
                s=25,
            )
            ax.plot([1, 5], [1, 5], "--", color="#333333", linewidth=1)
            ax.set(
                xlabel="Actual rating",
                ylabel="Predicted rating",
                title="Figure 8. Held-out rating errors",
                xlim=(1, 5),
                ylim=(1, 5),
            )
            fig.colorbar(scatter, ax=ax, label="Absolute error")
            fig.tight_layout()
            _save(fig, directory, "fig08_error_analysis.png")
