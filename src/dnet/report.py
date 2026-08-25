"""Validation report: the artefact an engineer reviews before approving an analytic.

The report puts the acceptance decision, the fleet metrics and the per-engine evidence on one page,
with the charts an EHM reviewer expects: what the analytic was looking at, when it alerted, and how
much warning that gave.
"""

from __future__ import annotations

import html
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from .spec import FailureModeSpec  # noqa: E402
from .validation import ValidationResult  # noqa: E402


def _plot_feature_trends(
    diagnoses, spec: FailureModeSpec, result: ValidationResult, path: Path
) -> None:
    feature = spec.diagnosis.severity_feature or spec.symptoms[0].feature
    faulted = set(result.per_engine[result.per_engine["faulted"]]["engine_id"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for engine_id, group in diagnoses.groupby("engine_id"):
        group = group.sort_values("flight")
        is_faulted = engine_id in faulted
        exonerated = bool(group.get("exonerated", pd.Series(dtype=bool)).any())
        if is_faulted:
            style = {"color": "#c1121f", "linewidth": 1.4, "alpha": 0.95, "zorder": 3}
        elif exonerated:
            style = {
                "color": "#f77f00",
                "linewidth": 1.2,
                "alpha": 0.9,
                "zorder": 2,
                "linestyle": "--",
            }
        else:
            style = {"color": "#adb5bd", "linewidth": 0.8, "alpha": 0.6, "zorder": 1}
        ax.plot(group["flight"], group[feature], **style)
        alerts = group[group["declared"]]
        if not alerts.empty:
            first = alerts.iloc[0]
            ax.plot(
                first["flight"],
                first[feature],
                marker="o",
                markersize=5,
                color="#003049" if is_faulted else "#f77f00",
                zorder=4,
            )
    ax.set_xlabel("flight")
    ax.set_ylabel(feature)
    ax.set_title(
        f"{spec.name}: {feature} by engine\n"
        "red = faulted, orange dashed = exonerated, grey = healthy, dot = first alert",
        fontsize=11,
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_detection_timing(result: ValidationResult, spec: FailureModeSpec, path: Path) -> None:
    detected = result.per_engine[result.per_engine["detected"]].sort_values("onset_flight")
    fig, ax = plt.subplots(figsize=(9, max(2.5, 0.35 * len(detected) + 1.2)))
    for i, (_, row) in enumerate(detected.iterrows()):
        ax.plot(
            [row["onset_flight"], row["actionable_flight"]],
            [i, i],
            color="#adb5bd",
            linewidth=6,
            solid_capstyle="butt",
        )
        ax.plot(row["first_alert_flight"], i, marker="|", markersize=16, color="#c1121f")
    ax.set_yticks(range(len(detected)))
    ax.set_yticklabels(detected["engine_id"])
    ax.set_xlabel("flight")
    ax.set_title(f"{spec.name}: alert (red) between fault onset and actionable severity (grey)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_report(
    diagnoses, result: ValidationResult, spec: FailureModeSpec, directory: str | Path
) -> Path:
    """Write ``<spec id>.html`` plus its charts into ``directory`` and return the HTML path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    trends_png = directory / f"{spec.id}_trends.png"
    timing_png = directory / f"{spec.id}_timing.png"
    _plot_feature_trends(diagnoses, spec, result, trends_png)
    _plot_detection_timing(result, spec, timing_png)

    status = "PASS" if result.passed else "FAIL"
    colour = "#2a9d8f" if result.passed else "#c1121f"
    metric_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v:.3f}</td></tr>" for k, v in result.metrics.items()
    )
    criteria_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>" for k, v in vars(result.criteria).items()
    )
    symptom_rows = "".join(
        "<tr><td>{name}</td><td>{feature}</td><td>{onset} &rarr; {sat} {units}</td>"
        "<td>{persistence}</td><td>{weight}{req}</td></tr>".format(
            name=html.escape(s.name),
            feature=html.escape(s.feature),
            onset=s.onset,
            sat=s.saturation,
            units=html.escape(s.units),
            persistence=s.persistence,
            weight=s.weight,
            req=" (required)" if s.required else "",
        )
        for s in spec.symptoms
    )
    engine_cols = [
        "engine_id",
        "faulted",
        "onset_flight",
        "first_alert_flight",
        "detected",
        "false_alarm",
        "lead_time_flights",
        "peak_confidence",
    ]
    failures = (
        "<p class='fail'>Unmet criteria: " + html.escape("; ".join(result.failures)) + "</p>"
        if result.failures
        else ""
    )

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(spec.name)} — validation report</title>
<style>
 body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; color: #1d2125;
        margin: 2.5rem auto; max-width: 60rem; line-height: 1.5; }}
 h1 {{ margin-bottom: .2rem; }}
 .status {{ display: inline-block; padding: .15rem .6rem; border-radius: .25rem; color: white;
            background: {colour}; font-weight: 600; }}
 table {{ border-collapse: collapse; margin: 1rem 0; font-size: .92rem; }}
 th, td {{ border: 1px solid #dee2e6; padding: .32rem .6rem; text-align: left; }}
 th {{ background: #f1f3f5; }}
 img {{ max-width: 100%; margin: 1rem 0; border: 1px solid #e9ecef; }}
 .muted {{ color: #6c757d; }}
 .fail {{ color: #c1121f; font-weight: 600; }}
</style></head><body>
<h1>{html.escape(spec.name)}</h1>
<p class="muted">{html.escape(spec.id)} · {spec.strand} strand
 · analytic <code>{html.escape(spec.analytic)}</code>
 · <span class="status">{status}</span></p>
<p>{html.escape(spec.description)}</p>
{failures}
<h2>Fleet metrics</h2>
<table><tr><th>metric</th><th>value</th></tr>{metric_rows}</table>
<h2>Acceptance criteria</h2>
<table><tr><th>criterion</th><th>value</th></tr>{criteria_rows}</table>
<h2>Symptoms as specified</h2>
<table><tr><th>symptom</th><th>feature</th><th>onset &rarr; saturation</th><th>persistence</th>
<th>weight</th></tr>{symptom_rows}</table>
<h2>What the analytic saw</h2>
<img src="{trends_png.name}" alt="feature trends">
<img src="{timing_png.name}" alt="detection timing">
<h2>Per-engine outcome</h2>
{result.per_engine[engine_cols].to_html(index=False, float_format=lambda v: f"{v:.2f}")}
</body></html>
"""
    out = directory / f"{spec.id}.html"
    out.write_text(document)
    return out
