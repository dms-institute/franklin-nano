"""Franklin Nano provides nanotechnology design and simulation tools.

The standalone package includes planar layouts, geometry checks, fabrication
models and materials benchmarks. Franklin Core can reference Nano artifacts
without importing this optional module.

Use capabilities() to inspect the simulation backends available locally.
The planner selects a chain of models for an observable, tolerance and budget.
Layout editing and process studies also have direct APIs outside the planner.
"""

from __future__ import annotations

__version__ = "0.2.0"

__all__ = [
    "Level",
    "NanoSystem",
    "Provenance",
    "Quantity",
    "Question",
    "capabilities",
    "default_ladder",
    "plan_for",
]


def __getattr__(name: str):
    # Lazy: importing the package should cost nothing. The simulation levels
    # pull in numpy and the identification stack, and a caller that only wants
    # to ask whether Nano exists should not pay for that.
    if name in {"Provenance", "Quantity"}:
        from .core.provenance import Provenance, Quantity

        return {"Provenance": Provenance, "Quantity": Quantity}[name]
    if name == "NanoSystem":
        from .core.system import NanoSystem

        return NanoSystem
    if name == "Question":
        from .core.question import Question

        return Question
    if name == "Level":
        from .simulation.ladder import Level

        return Level
    if name in {"default_ladder", "plan_for", "capabilities"}:
        from .simulation.ladder import capabilities, default_ladder, plan_for

        return {
            "default_ladder": default_ladder,
            "plan_for": plan_for,
            "capabilities": capabilities,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
