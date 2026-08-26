"""Migration of an incumbent analytic into a reviewable specification.

``cards`` reads the legacy data sets and printed listings, ``rules`` executes the migrated
specification, and ``compare`` proves the two agree engine by engine.
"""

from .cards import EngineRecord, FlightReport, read_fleet, read_flights, read_listing
from .compare import EquivalenceReport, compare
from .rules import LegacySpec, evaluate_engine, evaluate_fleet

__all__ = [
    "EngineRecord",
    "EquivalenceReport",
    "FlightReport",
    "LegacySpec",
    "compare",
    "evaluate_engine",
    "evaluate_fleet",
    "read_fleet",
    "read_flights",
    "read_listing",
]
