"""Seeded planar registration study for a declared geometric rule set."""

import hashlib
import json
from copy import deepcopy

import numpy as np

from .layout import validate, violations


def study(design, *, seed, samples, sigma_nm, width, spacing):
    """Independently perturb each feature's X/Y position without changing its shape."""
    validate(design)
    if type(samples) is not int or samples < 1 or type(seed) is not int or seed < 0:
        raise ValueError(
            "Positive integer sample count and nonnegative integer seed required"
        )
    if not np.isfinite(sigma_nm) or sigma_nm < 0:
        raise ValueError("Expected nonnegative displacement sigma")
    options = {
        "seed": seed,
        "samples": samples,
        "sigma_nm": sigma_nm,
        "width": width,
        "spacing": spacing,
    }
    payload = json.dumps([design, options], sort_keys=True, allow_nan=False).encode()
    rng = np.random.Generator(np.random.PCG64(seed))
    failures = []
    for trial in range(samples):
        shifted = deepcopy(design)
        for layer in shifted["layers"]:
            for feature in layer["rectangles"]:
                dx, dy = rng.normal(0, sigma_nm, 2)
                feature["x"] += float(dx)
                feature["y"] += float(dy)
        errors = violations(shifted, width=width, spacing=spacing)
        if errors:
            failures.append({"trial": trial, "violations": errors})
    return {
        "input_sha256": hashlib.sha256(payload).hexdigest(),
        "options": options,
        "model": "Independent Gaussian x/y displacement per rectangle, PCG64",
        "numpy_version": np.__version__,
        "simulated_pass_fraction": 1 - len(failures) / samples,
        "failures": failures,
        "measured": False,
    }
