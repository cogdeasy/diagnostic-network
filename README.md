# diagnostic-network

Authoring and validation framework for Diagnostic Networks in engine health monitoring.

A Diagnostic Network combines engine parameters into a pipeline that flags a failure mode before it
disrupts an aircraft. Today each one is hand-built, which is why a snapshot analytic takes 8 to 12
weeks and a continuous one around six months. The bottleneck is not the diagnostic thinking: it is
translating a failure-mode specification into code, and then re-doing that work when the
specification moves.

This repository turns the specification itself into the deliverable. An engineer writes a YAML
failure-mode spec; the framework executes it as the standard five-stage pipeline and scores it
against labelled historical data, with acceptance criteria as a gate in CI.

```
parameters -> model simulation -> features -> symptoms -> diagnosis
```

## Quickstart

```bash
pip install -e ".[dev]"

dnet specs                                       # list the failure modes that exist
dnet run --spec specs/hpt_efficiency_loss.yaml   # score every engine-flight, print the alerts
dnet validate                                    # apply each spec's acceptance criteria (exit 1 on fail)
dnet report --out reports                        # HTML validation report per failure mode
```

With no `--data` argument the commands run against a synthetic fleet with labelled, injected faults
(`src/dnet/data.py`), so the whole loop works before any real archive is connected. Point `--data`
and `--labels` at real snapshot or continuous extracts to run the same analytic unchanged.

## The two worked failure modes

| spec | strand | evidence | acceptance |
| --- | --- | --- | --- |
| `hpt_efficiency_loss` | snapshot | coordinated drift in cruise EGT, fuel flow, N2 and T30 residuals | detection 1.00, false alarm 0.00, median lead time ~20 flights |
| `fmv_stiction` | continuous | low-frequency limit cycle in fuel-flow tracking error that N1 follows coherently | detection 1.00, false alarm 0.00, alert on the flight the fault starts |

Both are validated over three independent draws of the fleet in `tests/test_end_to_end.py`, and the
numbers above are reproduced by `dnet validate`.

The snapshot case also carries the failure a naive trend monitor gets wrong: engines whose EGT
thermocouple is drifting look exactly like turbine deterioration in EGT alone. The spec handles it
by requiring corroboration from compressor exit temperature and by exonerating on the EGT-to-fuel-
flow decoupling, so those engines are never alerted.

## Writing a new failure mode

Add a YAML file to `specs/`. Nothing else is needed if it reuses an existing analytic:

```yaml
id: hpc_bleed_valve_stuck
name: HP compressor bleed valve stuck open
strand: snapshot
analytic: snapshot_performance      # feature builder registered in pipeline.py
parameters: [engine_id, flight, phase, altitude_ft, mach, tat_c, n1_pct, egt_c, fuel_flow_pph]

symptoms:                            # graded 0..1 between onset and saturation
  - name: fuel_flow_increase
    feature: dff_level
    direction: increase
    onset: 3.0
    saturation: 12.0
    persistence: 3                   # consecutive flights before it counts
    weight: 1.0
    required: true

exonerations:                        # conditions that suppress the diagnosis outright
  - name: egt_sensor_drift
    feature: degt_dff_decoupling
    direction: increase
    threshold: 15.0

acceptance:                          # the gate CI applies
  min_detection_rate: 0.9
  max_false_alarm_rate: 0.05
  min_median_lead_time: 5.0

diagnosis:
  confidence_threshold: 0.35
  min_symptoms: 2
  severity_feature: dff_level
  severity_scale: 20.0
```

A failure mode needing evidence no existing feature captures adds a builder instead of a pipeline:

```python
@feature_builder("vibration_orders")
def _vibration_orders(data: pd.DataFrame, network: DiagnosticNetwork) -> pd.DataFrame:
    ...  # one row per engine and flight, columns named by the spec's symptoms
```

## How the stages work

- **Model simulation** (`model.py`) predicts each parameter at the observed flight condition and
  subtracts it, per engine and per flight phase, so residuals mean "different from how this engine
  behaved when it entered service" rather than "different from the fleet". Swapping in a
  thermodynamic model or a Merlin surrogate is a change to this file alone.
- **Features** (`features.py`) reduce residuals to levels, trends and cross-parameter consistency
  over a rolling window of flights, or, for the continuous strand, to spectral descriptors of
  control-loop tracking error.
- **Symptoms** (`symptoms.py`) grade features between an onset and a saturation instead of applying
  a hard threshold, and only count once they have persisted, which is what stops single noisy
  flights raising alerts.
- **Diagnosis** (`diagnosis.py`) takes the weighted mean of the graded symptoms as confidence, and
  declares only when required symptoms are present, enough symptoms are active, confidence clears
  the threshold and no exoneration fires. Confidence is kept separate from the declaration so near
  misses stay visible to a reviewer.
- **Validation** (`validation.py`) scores against labels the way an EHM engineer judges an analytic:
  detection rate, false alarm rate, and how much warning arrives before the fault becomes
  actionable.

## Review and release

`dnet validate` is the CI gate: an analytic that stops meeting the acceptance criteria in its own
spec fails the build. `dnet report` produces the artefact an engineer reviews before approving —
metrics, the specified symptoms, what the analytic saw per engine, and when it alerted relative to
fault onset and actionable severity.
