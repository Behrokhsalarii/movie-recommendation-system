"""Command-line entry points for data, training, inference and reporting."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from recsys.config import load_config
from recsys.pipeline import run_pipeline
from recsys.report.quality import quality_passed, run_quality_gates
from recsys.service import load_bundle, recommendation_payload, similar_payload

app = typer.Typer(help="Reproducible movie recommendation research and serving CLI")


@app.command("run")
def run(
    config: Path | None = typer.Option(None, "--config"),  # noqa: B008
    skip_random: bool = typer.Option(False, "--skip-random"),  # noqa: B008
    skip_cold_start: bool = typer.Option(False, "--skip-cold-start"),  # noqa: B008
) -> None:
    """Train, tune, evaluate once, and write all artifacts."""
    settings = load_config(config)
    result = run_pipeline(
        settings, include_random=not skip_random, include_cold_start=not skip_cold_start
    )
    from recsys.report.build_report import build_report

    build_report(settings, result)
    typer.echo(
        f"Completed. Production model (validation): {result['tuning_metadata']['production_model_by_validation']}"
    )
    typer.echo(f"Artifacts: {settings.path('artifacts')}")


@app.command("report")
def report(config: Path | None = typer.Option(None, "--config")) -> None:  # noqa: B008
    """Rebuild the PDF, Markdown report, README and claim map from artifacts."""
    from recsys.report.build_report import build_report

    settings = load_config(config)
    build_report(settings)
    typer.echo(f"Report: {settings.root / 'reports/technical_report.pdf'}")


@app.command("quality")
def quality(config: Path | None = typer.Option(None, "--config")) -> None:  # noqa: B008
    """Run lint, strict type checking, tests and coverage; write quality.json."""
    settings = load_config(config)
    payload = run_quality_gates(settings)
    typer.echo(
        json.dumps({key: value for key, value in payload.items() if key != "commands"}, indent=2)
    )
    if not quality_passed(payload):
        raise typer.Exit(code=1)


@app.command("recommend")
def recommend(
    user: int = typer.Option(..., "--user"),  # noqa: B008
    k: int = typer.Option(10, "--k"),  # noqa: B008
    model: str | None = typer.Option(None, "--model"),  # noqa: B008
) -> None:
    """Print recommendations and their explanation as JSON."""
    payload = recommendation_payload(load_bundle(), user, k=k, model_name=model)
    typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))


@app.command("similar")
def similar(
    item: int = typer.Option(..., "--item"),  # noqa: B008
    k: int = typer.Option(10, "--k"),  # noqa: B008
    model: str = typer.Option("content", "--model"),  # noqa: B008
) -> None:
    """Print similar items as JSON."""
    typer.echo(json.dumps(similar_payload(load_bundle(), item, k=k, model_name=model), indent=2))


if __name__ == "__main__":
    app()
