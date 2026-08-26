# Working in this repository

- Python package under `src/dnet`, failure-mode specs under `specs/`, tests under `tests/`.
- Setup: `python -m venv .venv && .venv/bin/pip install -e ".[dev]"`.
- Before pushing: `ruff check .`, `pytest -q`, and `dnet validate` (the acceptance gate).
- A new failure mode is a YAML file in `specs/`, not new pipeline code. Only add a feature builder
  (`@feature_builder` in `pipeline.py`) when the evidence genuinely is not expressible with the
  existing features.
- Thresholds live in specs, never in code. If a spec change moves a metric, `dnet validate` must
  still pass on every seed used in `tests/test_end_to_end.py`.
- Detection performance is asserted in tests over multiple fleet seeds; do not weaken those
  assertions to make a change pass.
