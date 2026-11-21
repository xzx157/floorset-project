"""Public v1 geometry API; implementation and provenance live in v001."""

from .experiments.versions.v001_lp_geometry.checks import (
    HardCheck, SoftViolations, check_layout, evaluate_soft_constraints,
)
from .experiments.versions.v001_lp_geometry.contracts import (
    GeometryConfig, GeometryResult, ProblemInput,
)
from .experiments.versions.v001_lp_geometry.geometry import optimize_geometry
from .experiments.versions.v001_lp_geometry.objective import InputObjective
from .experiments.versions.v001_lp_geometry.topology import (
    SeparationTopology, extract_topology, validate_topology,
)

__all__ = [
    "GeometryConfig", "GeometryResult", "HardCheck", "InputObjective", "ProblemInput",
    "SeparationTopology", "SoftViolations", "check_layout", "evaluate_soft_constraints",
    "extract_topology", "optimize_geometry", "validate_topology",
]
