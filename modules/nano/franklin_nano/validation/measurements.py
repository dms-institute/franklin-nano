"""Compare matched predictions to independent scalar measurement records."""

import math


def compare(predictions, measurements):
    """Rows use matching sample IDs and units. Tolerances are explicit in the same unit."""
    if not predictions or predictions.keys() != measurements.keys():
        raise ValueError("Exactly matching nonempty sample IDs required")
    rows = {}
    for key, prediction in predictions.items():
        ref = measurements[key]
        if (
            not ref["source"].strip()
            or not ref["unit"]
            or ref["unit"] != prediction["unit"]
        ):
            raise ValueError("Missing provenance or incompatible units")
        observed, expected, tol = ref["value"], prediction["value"], ref["tolerance"]
        if not all(math.isfinite(x) for x in (observed, expected, tol)) or tol < 0:
            raise ValueError("Invalid measurement or tolerance")
        delta = expected - observed
        rows[key] = {
            "reference": ref,
            "predicted": expected,
            "error": delta,
            "relative_error": delta / observed if observed else None,
            "within_tolerance": abs(delta) <= tol,
        }
    return rows
