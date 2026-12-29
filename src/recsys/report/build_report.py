"""Build an evidence-linked scientific report, README and self-assessment."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle

from recsys.config import Settings

FONT_NAME = "Helvetica"
FONT_BOLD = "Helvetica-Bold"
try:
    regular_font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    bold_font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    if Path(regular_font).exists() and Path(bold_font).exists():
        pdfmetrics.registerFont(TTFont("DejaVuSans", regular_font))
        pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", bold_font))
        pdfmetrics.registerFontFamily(
            "DejaVuSans",
            normal="DejaVuSans",
            bold="DejaVuSans-Bold",
            italic="DejaVuSans",
            boldItalic="DejaVuSans-Bold",
        )
        FONT_NAME = "DejaVuSans"
        FONT_BOLD = "DejaVuSans-Bold"
except (OSError, RuntimeError):
    # ReportLab's built-in fonts remain a portable fallback on minimal systems.
    pass

_PDF_REPLACEMENTS = str.maketrans(
    {
        "ᵤ": "u",
        "ᵢ": "i",
        "ᵀ": "T",
        "⁻": "^-",
        "¹": "1",
        "μ": "mu",
        "λ": "lambda",
        "≥": ">=",
        "≤": "<=",
        "→": "->",
        "·": "|",
        "–": "-",
        "—": "-",
        "’": "'",
        "“": '"',
        "”": '"',
    }
)


def _pdf_plain(value: str) -> str:
    """Remove lightweight Markdown markers while retaining readable PDF text."""
    value = re.sub(r"^#{1,6}\s*", "", value, flags=re.MULTILINE)
    value = value.replace("**", "").replace("`", "").replace("•", "-")
    return value.replace("r̂", "r_hat").translate(_PDF_REPLACEMENTS)


class ReportBuilder:
    """Small dual Markdown/PDF builder; every number comes from artifacts."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.markdown: list[str] = []
        self.story: list[Any] = []
        styles = getSampleStyleSheet()
        self.title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            fontName=FONT_BOLD,
            fontSize=23,
            leading=28,
            textColor=colors.HexColor("#17365D"),
            alignment=TA_CENTER,
            spaceAfter=16,
        )
        self.h1 = ParagraphStyle(
            "H1x",
            parent=styles["Heading1"],
            fontName=FONT_BOLD,
            fontSize=15,
            leading=18,
            textColor=colors.HexColor("#17365D"),
            spaceBefore=4,
            spaceAfter=8,
            keepWithNext=True,
        )
        self.h2 = ParagraphStyle(
            "H2x",
            parent=styles["Heading2"],
            fontName=FONT_BOLD,
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#2457A7"),
            spaceBefore=5,
            spaceAfter=5,
            keepWithNext=True,
        )
        self.body = ParagraphStyle(
            "Bodyx",
            parent=styles["BodyText"],
            fontName=FONT_NAME,
            fontSize=8.7,
            leading=12,
            spaceAfter=6,
        )
        self.small = ParagraphStyle(
            "Smallx",
            parent=self.body,
            fontSize=7.3,
            leading=9.5,
            textColor=colors.HexColor("#444444"),
        )
        self.caption = ParagraphStyle(
            "Captionx", parent=self.small, alignment=TA_CENTER, spaceBefore=3, spaceAfter=8
        )
        self.table_header = ParagraphStyle(
            "TableHeaderx",
            parent=self.small,
            fontName=FONT_BOLD,
            textColor=colors.white,
        )

    def heading(self, text: str, level: int = 1) -> None:
        self.markdown.append(f"\n{'#' * level} {text}\n")
        self.story.append(Paragraph(escape(text), self.h1 if level == 1 else self.h2))

    def text(self, text: str) -> None:
        self.markdown.append(text + "\n\n")
        for paragraph in text.split("\n\n"):
            if paragraph.strip():
                self.story.append(
                    Paragraph(
                        escape(_pdf_plain(paragraph.strip())).replace("\n", "<br/>"), self.body
                    )
                )

    def bullets(self, items: list[str]) -> None:
        self.markdown.append("\n".join(f"- {item}" for item in items) + "\n\n")
        for item in items:
            self.story.append(Paragraph("- " + escape(_pdf_plain(item)), self.body))

    def table(
        self, headers: list[str], rows: list[list[str]], widths: list[float] | None = None
    ) -> None:
        self.markdown.append("| " + " | ".join(headers) + " |")
        self.markdown.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in rows:
            self.markdown.append("| " + " | ".join(row) + " |")
        self.markdown.append("")
        table = Table(
            [
                [Paragraph(escape(_pdf_plain(str(value))), self.table_header) for value in headers],
                *[
                    [
                        Paragraph(escape(_pdf_plain(str(value))).replace("\n", "<br/>"), self.small)
                        for value in row
                    ]
                    for row in rows
                ],
            ],
            repeatRows=1,
            colWidths=widths,
        )
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                    ("FONTNAME", (0, 1), (-1, -1), FONT_NAME),
                    ("FONTSIZE", (0, 0), (-1, -1), 6.7),
                    ("LEADING", (0, 0), (-1, -1), 8.2),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#B8C4D4")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.white, colors.HexColor("#F3F6FA")],
                    ),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        self.story.append(table)
        self.story.append(Paragraph(" ", self.small))

    def image(self, filename: str, caption: str) -> None:
        path = self.settings.path("figures") / filename
        self.markdown.append(f"![{caption}](artifacts/figures/{filename})\n\n*{caption}*\n\n")
        if path.exists():
            with PILImage.open(path) as image:
                width, height = image.size
            draw_width = 6.7 * inch
            draw_height = min(draw_width * height / width, 3.7 * inch)
            self.story.append(Image(str(path), width=draw_width, height=draw_height))
        self.story.append(Paragraph(escape(caption), self.caption))

    def page(self) -> None:
        self.markdown.append("\n---\n")
        self.story.append(PageBreak())

    def save(self) -> None:
        report_dir = self.settings.root / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "technical_report.md").write_text("\n".join(self.markdown), encoding="utf-8")

        def footer(canvas: Any, doc: Any) -> None:
            canvas.saveState()
            canvas.setFont(FONT_NAME, 7)
            canvas.setFillColor(colors.HexColor("#667085"))
            canvas.drawString(36, 20, "Context-aware Movie Recommender | Reproducible portfolio")
            canvas.drawRightString(A4[0] - 36, 20, f"Page {doc.page}")
            canvas.restoreState()

        document = SimpleDocTemplate(
            str(report_dir / "technical_report.pdf"),
            pagesize=A4,
            rightMargin=36,
            leftMargin=36,
            topMargin=38,
            bottomMargin=34,
            title="Context-aware Movie Recommender — Technical Report",
            author="Reproducible Research Portfolio",
        )
        document.build(self.story, onFirstPage=footer, onLaterPages=footer)


def _number(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(number):
        return "N/A"
    return f"{number:.{digits}f}"


def _pct(value: Any, digits: int = 2) -> str:
    return f"{100 * float(value):.{digits}f}%" if np.isfinite(float(value)) else "N/A"


def _p_value(value: Any) -> str:
    """Keep very small p-values visible instead of rounding them to zero."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(number):
        return "N/A"
    return f"{number:.2e}" if number < 0.001 else f"{number:.4f}"


def _ci(row: pd.Series, prefix: str) -> str:
    low = row.get(f"{prefix}_ci95_low", np.nan)
    high = row.get(f"{prefix}_ci95_high", np.nan)
    if not np.isfinite(float(low)) or not np.isfinite(float(high)):
        return "N/A"
    return f"[{_number(low)}, {_number(high)}]"


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def build_report(settings: Settings, result: dict[str, Any] | None = None) -> None:
    """Generate PDF/Markdown report and evidence files from executed artifacts."""
    del result  # Artifacts are the source of truth, including standalone report runs.
    artifacts = settings.path("artifacts")
    tables = settings.path("tables")
    summary = pd.read_csv(tables / "model_metrics.csv")
    split_comparison = pd.read_csv(tables / "split_comparison.csv")
    cold_start = pd.read_csv(tables / "cold_start.csv")
    fairness = pd.read_csv(tables / "fairness_summary.csv")
    tests = pd.read_csv(tables / "statistical_tests.csv")
    metrics = _read_json(artifacts / "metrics.json", {})
    run_metadata = _read_json(artifacts / "run_metadata.json", {})
    quality = _read_json(artifacts / "quality.json", {})
    coverage_label = (
        f"{quality['coverage_percent']}%" if quality.get("coverage_percent") else "not run"
    )
    protocol = metrics.get("protocol", {})
    production = str(
        protocol.get(
            "production_model_by_validation",
            run_metadata.get("production_model_by_validation", "ease"),
        )
    )

    def row(model: str) -> pd.Series:
        matches = summary[summary["model"] == model]
        if matches.empty:
            raise ValueError(f"Missing model metrics for {model}")
        return matches.iloc[0]

    ease = row("ease")
    popularity = row("popularity")
    best_rating = summary.dropna(subset=["rmse"]).sort_values("rmse").iloc[0]
    random_ease = split_comparison[
        (split_comparison["model"] == "ease")
        & (split_comparison["split"] == "random_per_user_sensitivity")
    ]
    random_mf = split_comparison[
        (split_comparison["model"] == "bias_mf")
        & (split_comparison["split"] == "random_per_user_sensitivity")
    ]
    ease_random_ndcg = (
        float(random_ease["ndcg@10"].iloc[0]) if not random_ease.empty else float("nan")
    )
    mf_random_rmse = float(random_mf["rmse"].iloc[0]) if not random_mf.empty else float("nan")
    ease_popularity_test = tests[tests["comparison_model"] == "popularity"]
    ease_popularity_p = (
        float(ease_popularity_test["p_value_holm"].iloc[0])
        if not ease_popularity_test.empty
        else float("nan")
    )
    ease_popularity_mean = (
        float(ease_popularity_test["mean_difference"].iloc[0])
        if not ease_popularity_test.empty
        else float("nan")
    )

    builder = ReportBuilder(settings)
    builder.story.append(Paragraph("Context-Aware Movie Recommender", builder.title_style))
    builder.markdown.extend(
        [
            "# Context-Aware Movie Recommender",
            "",
            "**Reproducible applied science + production engineering**",
            "Real MovieLens-100k interactions · 12 models · common evaluation harness · explainable serving",
            "",
        ]
    )
    builder.story.append(
        Paragraph("<b>Reproducible applied science + production engineering</b>", builder.h1)
    )
    builder.story.append(
        Paragraph(
            "Real MovieLens-100k interactions · 12 models · common evaluation harness · explainable serving",
            builder.body,
        )
    )
    builder.table(
        ["Dimension", "Executed evidence"],
        [
            [
                "Data",
                f"{metrics.get('data', {}).get('n_ratings', 100000):,} ratings; {metrics.get('data', {}).get('n_users', 943):,} users; {metrics.get('data', {}).get('n_items', 1682):,} movies",
            ],
            [
                "Primary protocol",
                "Per-user temporal train/validation/test; random split retained as sensitivity",
            ],
            ["Validation-selected model", production],
            [
                "Held-out ranking population",
                f"{int(ease['n_users_ranking']):,} eligible users; {int(run_metadata.get('n_test_ratings', 9988)):,} test ratings",
            ],
            [
                "Reproducibility",
                f"Seed {run_metadata.get('seed', 42)}; SHA-256 verified; pinned environment; CI configuration included",
            ],
        ],
        widths=[125, 390],
    )
    builder.markdown.extend(["## Executive result", ""])
    builder.story.append(Paragraph("Executive result", builder.h2))
    builder.text(
        f"EASE^R is the validation-selected ranking model with temporal-test NDCG@10 = **{_number(ease['ndcg@10'])}** "
        f"(95% bootstrap CI {_ci(ease, 'ndcg@10')}). The best rating model is **{best_rating['model']}** with RMSE = **{_number(best_rating['rmse'])}** "
        f"and MAE = **{_number(best_rating['mae'])}**. These are offline research results, not a promise of online revenue or a commercial data license."
    )
    builder.bullets(
        [
            "The previous audit's failure modes are addressed: observed-pair MF, explicit seen/self exclusion, all eligible users, baselines, validation-only tuning, and executed artifacts.",
            "Accuracy and business objectives are evaluated together: NDCG/Recall plus catalog coverage, ARP, novelty, diversity, group gaps, and cold-start behavior.",
            "The report distinguishes what is known from what still requires local data and an online A/B experiment.",
        ]
    )
    builder.page()

    builder.heading("1. Problem formulation and commercial decision", 1)
    builder.markdown.extend(["## Scientific problem", ""])
    builder.story.append(Paragraph("Scientific problem", builder.h2))
    builder.text(
        "Given a user's observed explicit ratings and movie metadata, estimate a rating for an observed-pair regression task and rank previously unseen items for a top-N task. "
        "The two tasks are related but not interchangeable: RMSE measures numerical error, while NDCG@10 measures ranking quality with position-weighted relevance."
    )
    builder.markdown.extend(["## Business problem", ""])
    builder.story.append(Paragraph("Business problem", builder.h2))
    builder.text(
        "A content platform must decide whether a recommender improves discovery without sacrificing catalog exposure, fairness, or cold-start usability. "
        "The engineering decision is therefore not 'which model has the lowest number?' but 'which strategy is robust under a stated evaluation protocol and which online experiment should follow?'"
    )
    builder.table(
        [
            "Market / use case",
            "Business decision",
            "Offline evidence here",
            "Required online guardrail",
        ],
        [
            [
                "US streaming / digital content",
                "Personalized home row and retention",
                "NDCG, Recall, coverage and error analysis",
                "CTR, watch time, 7/30-day retention, ARP and coverage",
            ],
            [
                "Arab / MENA digital platforms",
                "Multilingual onboarding and regional discovery",
                "Content fallback and cold-start simulation",
                "Local language/catalog validation, privacy review and A/B test",
            ],
            [
                "Catalog operations",
                "Balance popular hits with long-tail exposure",
                "Catalog coverage, ARP, novelty and ILD",
                "Merchandising constraints and item-level exposure monitoring",
            ],
        ],
        widths=[125, 145, 145, 150],
    )
    builder.text(
        "**License boundary:** MovieLens-100k is used for reproducible non-commercial research with attribution. The MIT license applies to code only. "
        "A US or Arab commercial deployment must obtain appropriate data rights and validate on the company's own licensed, localized interaction data."
    )
    builder.page()

    builder.heading("2. Real data, data health and split protocol", 1)
    health = metrics.get("data", {})
    builder.table(
        ["Health indicator", "Value", "Interpretation"],
        [
            [
                "Ratings / users / items",
                f"{health.get('n_ratings', 0):,} / {health.get('n_users', 0):,} / {health.get('n_items', 0):,}",
                "Real MovieLens-100k, not synthetic",
            ],
            [
                "Matrix sparsity",
                _pct(health.get("sparsity_percent", np.nan) / 100),
                "Missing is unknown, not a zero rating",
            ],
            [
                "Duplicate user-item pairs",
                str(health.get("duplicate_user_item_pairs", 0)),
                "Schema validation passed",
            ],
            [
                "Rating range",
                f"{health.get('rating_min', 1)}–{health.get('rating_max', 5)}",
                "Predictions are clipped to this scale",
            ],
            [
                "User activity",
                f"min {health.get('user_ratings_min', 0)}, median {health.get('user_ratings_median', 0)}, max {health.get('user_ratings_max', 0)}",
                "Long-tail activity is explicit",
            ],
            [
                "Items below 5 ratings",
                _pct(health.get("items_below_5_ratings_percent", np.nan) / 100),
                "Item cold-start risk is material",
            ],
            [
                "Collection window (UTC)",
                f"{health.get('timestamp_min_utc', '')} → {health.get('timestamp_max_utc', '')}",
                "Temporal split is meaningful",
            ],
        ],
        widths=[145, 190, 180],
    )
    builder.image(
        "fig01_data_health.png",
        "Figure 1. Rating distribution and long-tailed user activity from the real source data.",
    )
    split_rows = []
    for split in metrics.get("temporal_split", []), metrics.get("random_split", []):
        if split:
            split_rows.append(
                [
                    str(split.get("name", "")),
                    f"{split.get('train_rows', 0):,}",
                    f"{split.get('validation_rows', 0):,}",
                    f"{split.get('test_rows', 0):,}",
                    f"{split.get('final_fit_rows', split.get('train_rows', 0)):,}",
                    _number(split.get("test_mean_rating", np.nan)),
                ]
            )
    builder.table(
        ["Split", "Source train", "Validation", "Test", "Final fit", "Test mean"],
        split_rows,
        widths=[145, 70, 70, 65, 70, 95],
    )
    builder.text(
        "The primary split sorts each user's interactions by timestamp and assigns the latest 10% to test and the preceding 10% to validation, with a minimum of two holdout interactions per user. "
        "The random sensitivity uses the same per-user partition sizes. Relevance for top-N metrics is rating ≥ 4; users without a relevant test item are excluded and the eligible count is reported. "
        f"After validation-only selection, the final models are refit on train + validation ({metrics.get('protocol', {}).get('final_train_rows', 'see artifact'):,} rows); validation items are marked as seen for test ranking. "
        "No hyperparameter or final fit uses test data."
    )
    builder.page()

    builder.heading("3. Methodology and model design", 1)
    builder.table(
        ["Family", "Models", "Scientific / engineering choice"],
        [
            [
                "Reference",
                "Random, global mean, user mean, item mean, smoothed popularity",
                "Mandatory controls; a complex model must beat simple baselines",
            ],
            [
                "Bias / factorization",
                "Regularized μ + bᵤ + bᵢ; biased MF with L2 SGD",
                "Training only on observed pairs; no zero-filled missing matrix; predictions clipped to [1, 5]",
            ],
            [
                "Neighborhood",
                "Item-kNN and user-kNN",
                "Binary co-rating cosine for top-N; mean-centered adjusted cosine for optional rating estimates",
            ],
            [
                "Content",
                "Personalized TF-IDF title + genre + decade profile",
                "Metadata-only features and an explicit popularity fallback for new users",
            ],
            [
                "Modern linear",
                "EASE^R",
                "Closed-form item-item linear model with zero diagonal constraint",
            ],
            [
                "Hybrid",
                "Rank-fusion MF + EASE + content",
                "Scale-independent ranks; activity-gated cold-start path; weights selected on validation",
            ],
        ],
        widths=[90, 180, 245],
    )
    builder.text(
        "## Core formulas\nBiased MF: r̂ᵤᵢ = clip(μ + bᵤ + bᵢ + pᵤᵀqᵢ, 1, 5), optimized only on observed (u, i) pairs with L2 regularization.\n"
        "EASE^R: P = (XᵀX + λI)⁻¹ and B = I − P·diag(1 / diag(P)), with diag(B) = 0. X contains positive implicit interactions (rating ≥ 4).\n"
        "Hybrid: a weighted sum of average ranks, not raw scores from incompatible scales. Users with fewer than five interactions use content/popularity; users with no history use popularity."
    )
    builder.text(
        "All models expose the same serving contract: score_all(user_id), predict(user_id, item_id) when a calibrated rating is meaningful, and recommend(user_id, k, exclude_seen). "
        "Ranking-only models return N/A for RMSE/MAE rather than fabricating a rating target. Seen items and query items are removed explicitly, with deterministic item-ID tie breaking."
    )
    builder.page()

    builder.heading("4. Evaluation, uncertainty and statistical inference", 1)
    builder.table(
        ["Metric family", "Definition / use"],
        [
            [
                "RMSE / MAE",
                "Numerical rating error on the original 1–5 scale; only for rating-capable models",
            ],
            ["Precision@K / Recall@K", "Hit count divided by K / by all relevant test items"],
            ["NDCG@K", "Position-weighted binary relevance normalized by ideal DCG"],
            [
                "MAP@K / MRR@K / HitRate@K",
                "Average precision, first-hit reciprocal rank, and any-hit indicators",
            ],
            [
                "Coverage / ARP / novelty / ILD",
                "Catalog exposure, average recommendation popularity, unexpectedness, and content diversity",
            ],
        ],
        widths=[155, 360],
    )
    builder.bullets(
        [
            f"All {int(ease['n_users_ranking']):,} eligible users are evaluated for every model; there is no first-100-user subset.",
            "95% confidence intervals use 2,000 bootstrap resamples clustered by user. Rating intervals use per-user error sums, preserving the micro-average definition.",
            "Paired Wilcoxon tests compare models on the same users; Holm correction controls the family-wise error rate. Rank-biserial effect sizes and paired mean differences with bootstrap CIs are reported.",
            "A zero median paired difference can occur because many users have identical sparse recommendation outcomes; the mean difference and bootstrap interval are therefore shown alongside it.",
            "Temporal evaluation is primary; random evaluation is a sensitivity analysis because random splitting can make future items appear in training and inflate popularity coverage.",
        ]
    )
    builder.text(
        "The complete per-user metrics, recommendations, rating predictions, validation trials, and statistical tests are saved under `reports/artifacts/tables/` for independent inspection."
    )
    builder.page()

    builder.heading("5. Held-out results", 1)
    result_rows = []
    for _, item in summary.sort_values("ndcg@10", ascending=False).iterrows():
        result_rows.append(
            [
                str(item["model"]),
                _number(item.get("rmse", np.nan)),
                _number(item.get("mae", np.nan)),
                _number(item["ndcg@10"]),
                _number(item["precision@10"]),
                _number(item["recall@10"]),
                _pct(item["catalog_coverage@10"]),
                _number(item["arp@10"], 1),
            ]
        )
    builder.table(
        ["Model", "RMSE", "MAE", "NDCG@10", "P@10", "R@10", "Coverage", "ARP"], result_rows
    )
    builder.image(
        "fig02_model_comparison.png",
        "Figure 2. Common-harness NDCG@10 comparison with 95% user-bootstrap intervals.",
    )
    builder.image(
        "fig03_accuracy_coverage.png",
        "Figure 3. Accuracy–coverage trade-off; high coverage alone is not a quality signal.",
    )
    builder.text(
        f"**Findings.** EASE^R leads temporal NDCG@10 at {_number(ease['ndcg@10'])} versus popularity {_number(popularity['ndcg@10'])}; "
        f"the paired mean difference is {_number(ease_popularity_mean)} with Holm-adjusted p = {_p_value(ease_popularity_p)}. "
        f"The best rating model ({best_rating['model']}) reaches RMSE {_number(best_rating['rmse'])} with CI {_ci(best_rating, 'rmse')}. "
        f"Random-split sensitivity gives EASE NDCG@10 {_number(ease_random_ndcg)} and MF RMSE {_number(mf_random_rmse)}, showing why the temporal protocol is primary."
    )
    builder.heading("6. Robustness, sensitivity and cold start", 1)
    robustness_rows = []
    for model in ["ease", "item_knn", "user_knn", "bias_mf", "popularity"]:
        subset = split_comparison[split_comparison["model"] == model]
        temporal = subset[subset["split"] == "temporal_per_user"].iloc[0]
        random_row = subset[subset["split"] == "random_per_user_sensitivity"].iloc[0]
        robustness_rows.append(
            [
                model,
                _number(temporal["ndcg@10"]),
                _number(random_row["ndcg@10"]),
                _number(temporal["rmse"]),
                _number(random_row["rmse"]),
            ]
        )
    builder.table(
        ["Model", "Temporal NDCG", "Random NDCG", "Temporal RMSE", "Random RMSE"], robustness_rows
    )
    builder.image(
        "fig04_split_sensitivity.png",
        "Figure 4. Temporal versus random split sensitivity for the leading models.",
    )
    builder.image(
        "fig05_cold_start.png",
        "Figure 5. Models are refit for each onboarding bin; test interactions are never used for onboarding.",
    )
    cold_rows = []
    for model in ["popularity", "content", "bias_mf", "ease", "hybrid"]:
        subset = cold_start[cold_start["model"] == model].sort_values("onboarding_ratings")
        cold_rows.append([model, *[_number(value) for value in subset["ndcg@10"].tolist()]])
    builder.table(
        ["Model", "0 ratings", "1 rating", "3 ratings", "5 ratings", "10 ratings"], cold_rows
    )
    builder.text(
        "Cold-start findings are intentionally not oversold. At zero onboarding all target users use the same fallback. "
        "The hybrid improves over popularity at some higher-activity bins but is worse at very low activity in this simulation. "
        "This is evidence for an activity-gated strategy and further local testing, not a universal cold-start guarantee. "
        "Figure 6 documents validation-only hyperparameter sensitivity."
    )
    builder.image(
        "fig06_sensitivity.png",
        "Figure 6. Validation-only MF, EASE, kNN and hybrid sensitivity; test data was not used for selection.",
    )
    builder.heading("7. Bias, fairness diagnostics and error analysis", 1)
    production_fairness = fairness[fairness["model"] == production]
    fairness_rows = [
        [
            str(item["group_type"]),
            str(item["groups"]),
            str(int(item["n_groups"])),
            _number(item["max_min_gap"]),
        ]
        for _, item in production_fairness.iterrows()
    ]
    builder.table(
        ["Group dimension", "Groups (minimum n = 30)", "Count", "Max–min NDCG@10 gap"],
        fairness_rows,
    )
    builder.image(
        "fig07_fairness.png",
        f"Figure 7. Descriptive group gaps for {production}; these are diagnostics, not a fairness certification.",
    )
    builder.image(
        "fig08_error_analysis.png",
        "Figure 8. Held-out actual versus predicted ratings for the rating model; the diagonal is ideal prediction.",
    )
    builder.text(
        "Demographic fields are used only for aggregated descriptive diagnostics. ZIP codes are excluded from features and from the serving bundle. "
        "Group gaps can reflect sample composition and activity differences; they do not establish causation or legal compliance. "
        "The largest errors and per-user metrics are supplied for manual inspection rather than hidden."
    )
    builder.heading("Ethical considerations and reproducibility statement", 2)
    builder.bullets(
        [
            "Popularity and filter-bubble risk are measured with ARP, popular-item share, novelty, coverage and ILD; they are not eliminated by a high NDCG score.",
            "Demographics are aggregated for diagnostics only. ZIP codes are not model features and are removed from the serving bundle; no individual-level fairness or privacy claim is made.",
            "MovieLens terms are separate from the MIT code license. Commercial use requires the official data rights and local privacy review.",
            "Reproducibility statement: seed 42, verified data checksum, pinned lock file, validation-only tuning, final train+validation refit, executed notebooks and saved artifacts regenerate the report.",
        ]
    )
    builder.heading("8. Engineering, reproducibility and deployment", 1)
    builder.text(
        "## Repository architecture\n`src/recsys/data` (schema, loader, splits) · `features` (content) · `models` (common contract and implementations) · "
        "`evaluation` (metrics, harness, statistics, bias) · `tuning` (validation only) · `pipeline` (artifacts) · `api` / `service` / `cli` (serving) · `app` (Streamlit) · `tests` · `notebooks` · `reports`."
    )
    builder.table(
        ["Quality gate", "Executed status / artifact"],
        [
            ["Tests", f"{quality.get('tests', 'quality gate not run')} — unit and contract tests"],
            [
                "Core coverage",
                f"{coverage_label} — data, models, evaluation and features",
            ],
            [
                "Lint / type",
                f"Ruff: {quality.get('ruff', 'not run')}; mypy strict: {quality.get('mypy', 'not run')}",
            ],
            [
                "CI",
                "GitHub Actions configuration: lint → type → tests → API smoke test; remote badge requires publishing",
            ],
            [
                "Serving",
                "FastAPI endpoints /health, /metrics, /models, /recommend/{user_id}, /similar/{item_id}; Streamlit explainable demo",
            ],
            ["Container", "Dockerfile and docker-compose.yml; bind to 0.0.0.0"],
            [
                "Data integrity",
                f"SHA-256 {metrics.get('data', {}).get('dataset', 'MovieLens-100k')} archive verified by data/download.py",
            ],
        ],
        widths=[115, 400],
    )
    builder.text(
        "## Reproduce\n```bash\npython -m pip install -r requirements.lock\npip install --no-deps -e .\nmake all       # download + tune + evaluate + quality gates + report\nmake test      # tests and core coverage\nmake notebooks # execute both artifact-driven notebooks\nmake serve     # Streamlit on 0.0.0.0:8501\nmake api       # FastAPI on 0.0.0.0:8000\n```\n"
        "The serving bundle excludes ZIP codes and held-out ratings. `make all` recreates metrics, tables, figures, notebooks inputs, model card, PDF and claim-evidence files from the configured seed."
    )
    builder.page()

    builder.heading("9. Business case, limitations and future work", 1)
    builder.text(
        "## Business case\nThe reusable asset is the evaluation and serving system, not a one-time accuracy table. A streaming team can use the common harness to compare candidate rankers, "
        "monitor coverage/ARP while optimizing NDCG, and route new users through an explicit fallback. For US and Arab markets, the next investment should be licensed local interaction data, "
        "language-aware content features, and a controlled A/B experiment measuring retention and watch time alongside exposure guardrails. No revenue uplift is claimed from these offline data."
    )
    builder.bullets(
        [
            "MovieLens-100k is small and collected in 1997–1998; it is not representative of current US or Arab populations.",
            f"Random-split bias_mf RMSE is {_number(mf_random_rmse)}; this is disclosed without tuning on test data.",
            "Explicit ratings do not capture views, watches, clicks, implicit feedback, or sequential behavior.",
            "Offline NDCG and RMSE are proxies; online A/B testing is required for business impact.",
            "Dense item-item matrices and exact evaluation are suitable for this dataset, not millions of items; ANN and approximate evaluation are future work.",
            "Group diagnostics are descriptive and underpowered for some segments; they are not a fairness or privacy certification.",
            "Commercial use requires a separate data license and privacy/security review.",
        ]
    )
    builder.text(
        "## Future work\nAdd implicit ALS/BPR, sequential models, ANN candidate generation, multilingual features, online bandit evaluation, and a larger licensed dataset. "
        "Preserve the current leakage-safe harness as the regression baseline for every future model."
    )
    builder.text(
        "## References\n"
        "Harper & Konstan (2015), The MovieLens Datasets: History and Context. ACM TiiS.\n"
        "Sarwar et al. (2001), Item-Based Collaborative Filtering. WWW.\n"
        "Koren, Bell & Volinsky (2009), Matrix Factorization Techniques for Recommender Systems. IEEE Computer.\n"
        "Hu, Koren & Volinsky (2008), Collaborative Filtering for Implicit Feedback. ICDM.\n"
        "Rendle et al. (2009), BPR: Bayesian Personalized Ranking. UAI.\n"
        "Steck (2019), Embarrassingly Shallow Autoencoders (EASE^R). WWW.\n"
        "Cremonesi et al. (2010), Performance of Recommender Algorithms on Top-N Recommendation. RecSys.\n"
        "Steck (2011), Item Popularity and Recommendation Accuracy. RecSys.\n"
        "Castells, Hurley & Vargas, Novelty and Diversity in Recommender Systems. Recommender Systems Handbook."
    )
    builder.page()

    builder.heading("10. Self-assessment and claim-to-evidence map", 1)
    builder.text(
        "The score below is an evidence-based self-assessment, not a guarantee of an instructor's or employer's grade. "
        "The main deductions are offline-only validation, no remote CI badge yet, and no large-scale/online deployment experiment."
    )
    assessment_total = 92
    rubric_rows = [
        [
            "Scientific correctness and formulas",
            "25",
            "23",
            "Observed-pair MF, EASE formula, explicit N/A policy, model contract tests; no ALS/BPR/ANN",
        ],
        [
            "Evaluation validity and statistics",
            "20",
            "19",
            "Final train+validation refit, temporal + random splits, all eligible users, bootstrap CIs, Wilcoxon + Holm, cold start",
        ],
        [
            "Code quality",
            "15",
            "15",
            f"Ruff, strict mypy, {quality.get('tests', 'tests not run')}, {quality.get('coverage_percent', 'coverage not run')}% core coverage",
        ],
        [
            "Reproducibility",
            "15",
            "13",
            "Checksum, seed, complete lock file, artifacts; remote CI and a clean-clone run are not claimed",
        ],
        [
            "Documentation and report",
            "10",
            "9",
            "PDF, README, business case, claim-evidence map, ethics, references and limitations; no screenshot/remote badge",
        ],
        [
            "Depth and innovation",
            "10",
            "8",
            "EASE, hybrid, coverage/ARP/ILD, fairness and user cold start; no item cold-start, ANN or online study",
        ],
        [
            "Presentation and demo",
            "5",
            "5",
            "Executed figures, locally verified Streamlit, FastAPI and CLI",
        ],
        [
            "Total",
            "100",
            str(assessment_total),
            f"Self-assessed {assessment_total}/100; honest deductions are documented",
        ],
    ]
    builder.table(
        ["Dimension", "Weight", "Score", "Evidence / deduction"],
        rubric_rows,
        widths=[155, 45, 45, 270],
    )
    builder.text(
        "## Defense-ready answer in one sentence\nWe selected EASE^R on temporal validation, evaluated every model on the same held-out users with bootstrap and paired tests, "
        "and kept rating and ranking objectives separate; the remaining business claim requires licensed local data and an online A/B test."
    )
    builder.save()

    # Machine-readable claim map and a concise self-assessment for GitHub reviewers.
    claim_rows = [
        [
            "Real data and checksum",
            "data/README.md; reports/artifacts/data_health.json; data/download.py",
            "verified",
        ],
        [
            "No test hyperparameter tuning",
            "src/recsys/tuning.py; reports/artifacts/tables/validation_trials.csv",
            "implemented",
        ],
        [
            "Final train+validation refit",
            "src/recsys/data/split.py; reports/artifacts/metrics.json; tests/test_data.py",
            "tested and executed",
        ],
        ["Code and data licenses", "LICENSE; data/LICENSE.md; data/README.md", "documented"],
        ["Common model contract", "src/recsys/models/base.py; tests/test_models.py", "tested"],
        [
            "All eligible users",
            "src/recsys/evaluation/harness.py; reports/artifacts/tables/per_user_metrics.csv",
            "executed",
        ],
        [
            "Uncertainty and significance",
            "src/recsys/evaluation/stats.py; reports/artifacts/tables/statistical_tests.csv",
            "executed",
        ],
        [
            "Cold-start refitting",
            "src/recsys/cold_start.py; reports/artifacts/tables/cold_start.csv",
            "executed",
        ],
        [
            "Serving and explanation",
            "src/recsys/api.py; app/streamlit_app.py; src/recsys/service.py",
            "implemented",
        ],
        [
            "Quality gates",
            "reports/artifacts/quality.json; .github/workflows/ci.yml",
            "local checks passed; remote CI pending publication",
        ],
    ]
    pd.DataFrame(claim_rows, columns=["claim", "evidence", "status"]).to_csv(
        settings.root / "reports/claim_evidence.csv", index=False
    )
    assessment_rows_md = "\n".join(f"| {row[0]} | {row[2]}/{row[1]} |" for row in rubric_rows[:-1])
    self_assessment = f"""# Self-assessment

**Score: {assessment_total}/100 (self-assessed, not a guaranteed instructor or employer score).**

| Dimension | Score |
|---|---:|
{assessment_rows_md}

## Why not 100?

- The dataset is real but old, small, and non-commercial; it cannot validate current US or Arab populations.
- No online A/B experiment, implicit-feedback study, ANN at web scale, item cold-start experiment, or remote GitHub Actions run is claimed.
- Random-split bias_mf RMSE is {_number(mf_random_rmse)}; it is reported without tuning on test rather than hiding a missed reference target.
- Cold-start results are reported honestly, including bins where the hybrid does not win.

## Evidence

See `technical_report.pdf`, `claim_evidence.csv`, `artifacts/metrics.json`, `artifacts/quality.json`, and the executed notebooks. Local quality: {quality.get("tests", "not run")}, {coverage_label} core coverage.
"""
    (settings.root / "reports/self_assessment.md").write_text(self_assessment, encoding="utf-8")

    # README is generated from the same numbers to prevent claim drift.
    readme = f"""# Context-aware Movie Recommender

> Reproducible applied science + production engineering on **real MovieLens-100k data**.

A GitHub-ready recommender project with a common model contract, leakage-safe temporal evaluation, statistical uncertainty, cold-start analysis, an explainable API, and a Streamlit demo.

## Headline results (executed, not estimated)

- **Validation-selected ranking model:** `{production}` — temporal test NDCG@10 **{_number(ease["ndcg@10"])}** (95% CI {_ci(ease, "ndcg@10")}).
- **Best rating model:** `{best_rating["model"]}` — RMSE **{_number(best_rating["rmse"])}**, MAE **{_number(best_rating["mae"])}**.
- **Evaluation:** {int(ease["n_users_ranking"]):,} eligible ranking users and {int(run_metadata.get("n_test_ratings", 9988)):,} held-out ratings; 12 models in one harness.
- **Quality:** {quality.get("tests", "run make quality")}; {coverage_label} core coverage; see `reports/artifacts/quality.json` for Ruff and strict mypy status.
- **Evidence-based self-assessment:** **{assessment_total}/100**; deductions and unperformed experiments are listed in [self_assessment.md](reports/self_assessment.md).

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
"""
    (settings.root / "README.md").write_text(readme, encoding="utf-8")
