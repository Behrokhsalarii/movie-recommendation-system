"""Executable quality gates with a machine-readable evidence artifact."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from recsys.config import Settings


def _environment(settings: Settings) -> dict[str, str]:
    environment = os.environ.copy()
    source = str(settings.root / "src")
    environment["PYTHONPATH"] = source + (
        os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    environment["MPLCONFIGDIR"] = "/tmp/recsys-matplotlib"
    return environment


def _run(command: list[str], settings: Settings) -> dict[str, Any]:
    completed = subprocess.run(  # noqa: S603 - fixed, repository-local commands only
        command,
        cwd=settings.root,
        env=_environment(settings),
        capture_output=True,
        text=True,
        check=False,
    )
    output = completed.stdout + "\n" + completed.stderr
    result: dict[str, Any] = {
        "command": " ".join(command),
        "returncode": completed.returncode,
        "passed": completed.returncode == 0,
    }
    result["output"] = output[-12000:]
    return result


def _parse_pytest(output: str) -> tuple[str, str]:
    passed = re.search(r"(\d+) passed", output)
    coverage = re.search(r"Total coverage:\s*([0-9.]+)%", output)
    if coverage is None:
        coverage = re.search(r"TOTAL\s+\d+\s+\d+\s+\d+\s+\d+\s+([0-9.]+)%", output)
    return (
        f"{passed.group(1)} passed" if passed else "not confirmed",
        coverage.group(1) if coverage else "not confirmed",
    )


def run_quality_gates(settings: Settings) -> dict[str, Any]:
    """Run Ruff, strict mypy, tests and core coverage; always save the result."""
    commands = [
        [sys.executable, "-m", "ruff", "check", "src", "tests", "app", "data"],
        [sys.executable, "-m", "mypy", "src/recsys"],
        [
            sys.executable,
            "-m",
            "pytest",
            "--cov=recsys.data",
            "--cov=recsys.models",
            "--cov=recsys.evaluation",
            "--cov=recsys.features",
            "--cov-report=term-missing",
            "--cov-fail-under=85",
            "-q",
        ],
    ]
    results = [_run(command, settings) for command in commands]
    pytest_output = str(results[-1].get("output", ""))
    tests, coverage = _parse_pytest(pytest_output)
    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "tests": tests,
        "coverage_percent": coverage,
        "ruff": "passed" if results[0]["passed"] else "failed",
        "mypy": "passed" if results[1]["passed"] else "failed",
        "commands": results,
    }
    path = settings.path("artifacts") / "quality.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def quality_passed(payload: dict[str, Any]) -> bool:
    """Return whether every recorded quality gate passed."""
    return all(bool(command["passed"]) for command in payload.get("commands", []))


def quality_path(settings: Settings) -> Path:
    """Return the quality evidence path."""
    return settings.path("artifacts") / "quality.json"
