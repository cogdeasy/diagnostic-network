"""Command line entry point: author a spec, run it, validate it, report on it.

    dnet specs                                  list the failure modes in the spec directory
    dnet run --spec specs/hpt_efficiency_loss.yaml
    dnet validate --spec specs/fmv_stiction.yaml
    dnet report --out reports
    dnet serve                                  browser console for authoring a spec against data
    dnet legacy-verify --legacy-spec specs/legacy/ehm_fleet_alerting.yaml \
        --fleet data/fleet.dat --flights data/flights.dat \
        --listing ehm.lis --run-date 960209

``validate`` exits non-zero when the acceptance criteria in the spec are not met, so it can be the
gate in CI that decides whether an analytic is ready for engineering review. ``legacy-verify``
exits non-zero when a migrated analytic disagrees with the system it replaces.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .data import ContinuousConfig, FleetConfig, generate_continuous, generate_fleet
from .legacy import LegacySpec, compare, evaluate_fleet, read_fleet, read_flights, read_listing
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


def cmd_serve(args: argparse.Namespace) -> int:
    """Serve the authoring console. Requires the optional ``web`` extra."""
    import uvicorn

    from .web import create_app

    uvicorn.run(create_app(args.spec_dir), host=args.host, port=args.port)
    return 0


def cmd_legacy_verify(args: argparse.Namespace) -> int:
    """Score a migrated analytic against the incumbent system's own output on the same data."""
    spec = LegacySpec.load(args.legacy_spec)
    fleet = read_fleet(args.fleet)
    reports = read_flights(args.flights, fleet)
    evaluated = evaluate_fleet(fleet, spec, args.run_date)

    print(f"{spec.id}: {len(fleet)} engines, {reports} flight reports, run date {args.run_date}")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        evaluated.drop(columns=["rules_fired"]).to_csv(out / f"{spec.id}_sweep.csv", index=False)

    if not args.listing:
        print(evaluated[["esn", "egtm", "rate", "alert", "reason"]].to_string(index=False))
        return 0

    report = compare(evaluated, read_listing(args.listing))
    print(report.summary())
    if not report.differences.empty:
        print(report.differences.to_string(index=False))
    return 0 if report.equivalent else 1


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

    p_serve = sub.add_parser("serve", help="serve the browser authoring console")
    p_serve.add_argument("--spec-dir", default=str(DEFAULT_SPEC_DIR))
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=cmd_serve)

    p_legacy = sub.add_parser(
        "legacy-verify",
        help="check a migrated analytic against the incumbent system's printed output",
    )
    p_legacy.add_argument("--legacy-spec", required=True, help="migrated specification")
    p_legacy.add_argument("--fleet", required=True, help="fleet master card-image file")
    p_legacy.add_argument("--flights", required=True, help="flight report card-image file")
    p_legacy.add_argument("--listing", help="incumbent listing to compare against")
    p_legacy.add_argument("--run-date", required=True, help="YYMMDD run date of the sweep")
    p_legacy.add_argument("--out", help="directory to write the migrated sweep to")
    p_legacy.set_defaults(func=cmd_legacy_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
