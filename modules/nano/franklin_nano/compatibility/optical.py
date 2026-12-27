"""Common result of a scalar optical compatibility check."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Finding:
    """The estimate and its limit share the units described in detail."""

    check: str
    passed: bool
    detail: str
    measured: float
    required: float
