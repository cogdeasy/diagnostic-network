"""Command line entry point: author a spec, run it, validate it, report on it.

    dnet specs                                  list the failure modes in the spec directory
    dnet run --spec specs/hpt_efficiency_loss.yaml
    dnet validate --spec specs/fmv_stiction.yaml
    dnet report --out reports

``validate`` exits non-zero when the acceptance criteria in the spec are not met, so it can be the
gate in CI that decides whether an analytic is ready for engineering review.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .data import ContinuousConfig, FleetConfig, generate_continuous, generate_fleet
from .pipeline import DiagnosticNetwork
from .report import write_report
from .spec import FailureModeSpec, load_specs
from .validation import ValidationResult, validate

DEFAULT_SPEC_DIR = Path("specs")


def _load_data(
    spec: FailureModeSpec, args: argparse.Namespace
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(data, labels)`` for a spec, from disk if given and synthetic otherwise."""
    if args.data:
        data = (
            pd.read_parquet(args.data) if args.data.endswith(".parquet") else pd.read_csv(args.data)
        )
        labels = pd.read_csv(args.labels) if args.labels else pd.DataFrame(columns=["engine_id"])
        return data, labels
    if spec.strand == "snapshot":
        return generate_fleet(FleetConfig(seed=args.seed))
    return generate_continuous(ContinuousConfig(seed=args.seed))


def _run_spec(
    spec: FailureModeSpec, args: argparse.Namespace
) -> tuple[pd.DataFrame, ValidationResult]:
    data, labels = _load_data(spec, args)
    diagnoses = DiagnosticNetwork(spec).run(data)
    result = validate(diagnoses, labels, spec.id, criteria=spec.acceptance)
    return diagnoses, result


def _selected_specs(args: argparse.Namespace) -> list[FailureModeSpec]:
    if getattr(args, "spec", None):
        return [FailureModeSpec.load(args.spec)]
    return load_specs(args.spec_dir)


def cmd_specs(args: argparse.Namespace) -> int:
    for spec in load_specs(args.spec_dir):
        required = ", ".join(s.name for s in spec.required_symptoms) or "none"
        print(f"{spec.id:24} {spec.strand:11} {len(spec.symptoms)} symptoms  required: {required}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    for spec in _selected_specs(args):
        diagnoses, _ = _run_spec(spec, args)
        alerts = diagnoses[diagnoses["declared"]]
        first = alerts.groupby("engine_id")["flight"].min().sort_values()
        print(f"{spec.id}: {len(diagnoses)} engine-flights scored, {len(first)} engines alerting")
        for engine_id, flight in first.items():
            row = alerts[(alerts["engine_id"] == engine_id) & (alerts["flight"] == flight)].iloc[0]
            print(
                f"  {engine_id}  first alert flight {int(flight):>4}  "
                f"confidence {row['confidence']:.2f}  severity {row['severity']:.2f}"
            )
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            diagnoses.to_csv(out / f"{spec.id}_diagnoses.csv", index=False)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    failed = False
    for spec in _selected_specs(args):
        _, result = _run_spec(spec, args)
        print(result.to_markdown())
        failed |= not result.passed
    return 1 if failed else 0


def cmd_report(args: argparse.Namespace) -> int:
    for spec in _selected_specs(args):
        diagnoses, result = _run_spec(spec, args)
        path = write_report(diagnoses, result, spec, args.out)
        print(f"{spec.id}: {'PASS' if result.passed else 'FAIL'} -> {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dnet", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser, *, spec_optional: bool = True) -> None:
        p.add_argument("--spec", help="path to a single failure-mode spec")
        p.add_argument("--spec-dir", default=str(DEFAULT_SPEC_DIR), help="directory of specs")
        p.add_argument("--data", help="parquet or csv of flight data; synthetic fleet if omitted")
        p.add_argument("--labels", help="csv of ground-truth labels, used with --data")
        p.add_argument("--seed", type=int, default=7, help="seed for the synthetic fleet")

    p_specs = sub.add_parser("specs", help="list available failure-mode specs")
    p_specs.add_argument("--spec-dir", default=str(DEFAULT_SPEC_DIR))
    p_specs.set_defaults(func=cmd_specs)

    p_run = sub.add_parser("run", help="run a Diagnostic Network over flight data")
    add_common(p_run)
    p_run.add_argument("--out", help="directory to write per-engine-flight diagnoses to")
    p_run.set_defaults(func=cmd_run)

    p_validate = sub.add_parser("validate", help="score against labels and apply acceptance gates")
    add_common(p_validate)
    p_validate.set_defaults(func=cmd_validate)

    p_report = sub.add_parser("report", help="write an HTML validation report")
    add_common(p_report)
    p_report.add_argument("--out", default="reports", help="output directory")
    p_report.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
