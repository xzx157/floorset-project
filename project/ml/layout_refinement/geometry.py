"""Public v2 API: block offsets inside fixed, explicitly decoded rooms."""

from .experiments.versions.v001_lp_geometry.checks import SoftViolations, evaluate_soft_constraints
from .experiments.versions.v001_lp_geometry.contracts import ProblemInput
from .experiments.versions.v001_lp_geometry.objective import InputObjective
# DAG utilities remain useful to the outer topology search, not as LP rooms.
from .experiments.versions.v001_lp_geometry.topology import (
    SeparationTopology, extract_topology, validate_topology,
)
from .experiments.versions.v002_fixed_rooms.checks import RoomCheck as HardCheck, check_layout
from .experiments.versions.v002_fixed_rooms.geometry import GeometryConfig, GeometryResult, optimize_geometry
from .experiments.versions.v002_fixed_rooms.rooms import FixedRooms, as_fixed_rooms

__all__ = [
    "FixedRooms", "GeometryConfig", "GeometryResult", "HardCheck", "InputObjective", "ProblemInput",
    "SeparationTopology", "SoftViolations", "check_layout", "evaluate_soft_constraints",
    "as_fixed_rooms", "extract_topology", "optimize_geometry", "validate_topology",
]
