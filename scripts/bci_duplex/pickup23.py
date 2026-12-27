"""Conditional read-beam pickup at an inert charge detector. No device control."""

import argparse
import itertools
import json
import math
from pathlib import Path


def extrema(dt, tau, n):
    """Extrema of integrated high-pass current per ampere and per unit modulation.

    Each adjacent aligned pair is 01 or 10. The capacitor low-pass state at
    pair boundaries lies between the fixed points for repeated 10 and 01.
    Include zero as the dark initial condition. Linear propagation makes
    endpoints sufficient. Test either phase and a dark tail after any pair.
    """
    if not 0 < dt <= tau or not math.isfinite(tau) or type(n) is not int or n < 1:
        raise ValueError("Invalid timebase or integration gate")
    decay = math.exp(-dt / tau)
    extrema = []
    for phase in (0, 1):
        pairs = (n + phase + 1) // 2
        for pattern in itertools.product((0, 1), repeat=pairs):
            bins = [b for p in pattern for b in (p, 1 - p)]
            for end in range(0, 2 * pairs + 1, 2):
                for state in (0.0, decay / (1 + decay), 1 / (1 + decay)):
                    q = 0.0
                    for i, level in enumerate(bins[: n + phase]):
                        after = decay * state + (1 - decay) * (level if i < end else 0)
                        if i >= phase:
                            q += tau * (after - state)
                        state = after
                    extrema.append(q)
    return min(extrema), max(extrema)


def run():
    from .recovery23 import audit, f, m

    design = audit(f.SOURCE)
    spec = audit(m.ROOT / "preflight23.json")
    dt = design["required_period_s"]
    gate = m.pc.GATE_S
    n = round(gate / dt)
    if not math.isclose(gate, n * dt):
        raise ValueError("Fractional gate")
    tau = design["budget"]["tau_s"]
    lo, hi = extrema(dt, tau, n)
    ratio = design["budget"]["command_neighbor_ratio"]
    # A second component at the low beam level turns on and off with a burst.
    scale = (1 - ratio) * max(-lo, hi) + ratio * tau * (-math.expm1(-gate / tau))
    per_gain = spec["read_peak_at_actuator_w"] * scale
    q = abs(design["reference_c"][0])
    margin = min(0.25 * q, 5 * design["noise_c"] - q * ratio)
    if margin <= 0:
        raise ValueError("No nominal neighbor headroom")
    result = dict(
        candidate="23",
        source="simulation",
        physical_test_ready=False,
        scope="Conditional continuous read overlap with a grid-aligned inert detector gate",
        gate_s=gate,
        bins=n,
        tau_s=tau,
        minimum_s=lo,
        maximum_s=hi,
        absolute_charge_bound_per_a_w=per_gain,
        quiet_limit_c=5 * design["noise_c"],
        neighbor_charge_c=q * ratio,
        deterministic_headroom_c=margin,
        sufficient_abs_responsivity_below_a_w=margin / per_gain,
        measured_read_responsivity_a_w=None,
    )
    m.temporal.save(
        "pickup23",
        result,
        [
            Path(__file__),
            f.SOURCE,
            m.ROOT / "preflight23.json",
            Path(m.pc.__file__),
            Path(m.temporal.__file__),
        ],
    )
    print(json.dumps(result))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
