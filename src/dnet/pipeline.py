"""The Diagnostic Network itself: parameters -> model -> features -> symptoms -> diagnosis.

The stages are fixed; what varies between failure modes is the spec and the feature builder it
names. A new analytic therefore reuses this pipeline and supplies either an existing builder or a
new one registered under ``@feature_builder``.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from .diagnosis import diagnose
from .features import continuous_features, snapshot_features
from .model import PerformanceModel
from .spec import FailureModeSpec
from .symptoms import evaluate_symptoms

FeatureBuilder = Callable[[pd.DataFrame, "DiagnosticNetwork"], pd.DataFrame]

_BUILDERS: dict[str, FeatureBuilder] = {}


def feature_builder(name: str) -> Callable[[FeatureBuilder], FeatureBuilder]:
    """Register a feature builder under the name a spec's ``analytic`` field refers to."""

    def decorator(fn: FeatureBuilder) -> FeatureBuilder:
        _BUILDERS[name] = fn
        return fn

    return decorator


def get_builder(name: str) -> FeatureBuilder:
    if name not in _BUILDERS:
        raise KeyError(f"unknown analytic {name!r}; registered: {sorted(_BUILDERS)}")
    return _BUILDERS[name]


@feature_builder("snapshot_performance")
def _snapshot_performance(data: pd.DataFrame, network: DiagnosticNetwork) -> pd.DataFrame:
    """Gas-path residual levels and trends, the standard basis for snapshot analytics."""
    if network.model is None:
        network.model = PerformanceModel().fit(data)
    residuals = network.model.residuals(data)
    return snapshot_features(residuals, window=network.window)


@feature_builder("continuous_spectral")
def _continuous_spectral(data: pd.DataFrame, network: DiagnosticNetwork) -> pd.DataFrame:
    """Spectral description of control-loop tracking error, for dynamic failure modes."""
    return continuous_features(data, sample_rate_hz=network.sample_rate_hz)


class DiagnosticNetwork:
    """Executable form of a :class:`~dnet.spec.FailureModeSpec`."""

    def __init__(
        self,
        spec: FailureModeSpec,
        model: PerformanceModel | None = None,
        window: int = 10,
        sample_rate_hz: float = 1.0,
    ) -> None:
        self.spec = spec
        self.model = model
        self.window = window
        self.sample_rate_hz = sample_rate_hz
        self.builder = get_builder(spec.analytic)

    def check_parameters(self, data: pd.DataFrame) -> None:
        """Fail loudly if the data set does not carry every parameter the spec depends on."""
        missing = [p for p in self.spec.parameters if p not in data.columns]
        if missing:
            raise KeyError(
                f"spec {self.spec.id!r} needs parameters absent from the data: {missing}"
            )

    def features(self, data: pd.DataFrame) -> pd.DataFrame:
        self.check_parameters(data)
        return self.builder(data, self)

    def run(self, data: pd.DataFrame) -> pd.DataFrame:
        """Run every stage and return one row per engine and flight with the diagnosis."""
        features = self.features(data)
        symptoms = evaluate_symptoms(features, self.spec)
        return diagnose(symptoms, self.spec)
