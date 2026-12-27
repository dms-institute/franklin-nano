"""Test the recorded microscope timing against the balanced two-site optical code."""

import argparse
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import exposure_matrix as em

from .recovery23 import audit, f, m


def run():
    d = audit(f.SOURCE)
    b, _ = m.design()
    v = b.values
    width = f.c.WIDTH
    dt = d["required_period_s"]
    camera = em.rolling(
        v["camera_rows"], v["line_time_s"], v["frame_period_s"], v["exposure_s"], width, dt
    )
    fast = em.rolling(1, 0, dt, dt, width, dt)
    measured = em.diagnostics(camera)
    ideal = em.diagnostics(fast)
    # Swap a single complementary symbol. The simultaneous second site is its complement.
    pair = measured["blind_pairs"][0]
    x = f.sim.marker.pattern(f.j.N, width, f.sim.SEEDS[0])[0, 0].astype(float)
    y = x.copy()
    y[:, 2 * pair : 2 * pair + 2] = x[:, 2 * pair : 2 * pair + 2][:, ::-1]
    err = float(np.max(abs(camera @ (x - y).T)))
    if not err < 1e-10 or not np.allclose(fast, np.eye(width)):
        raise ArithmeticError("Optical indistinguishability check failed")
    m.temporal.save(
        "camera23",
        dict(
            candidate="23",
            source="simulation",
            physical_test_ready=False,
            scope="Linear noiseless exposure model, aligned write and constant brightness",
            frame_period_s=v["frame_period_s"],
            line_s=v["line_time_s"],
            exposure_s=v["exposure_s"],
            rows=v["camera_rows"],
            bin_s=dt,
            planned=measured,
            ideal=ideal,
            example_pair=pair,
            max_absolute_bin_difference=err,
            example_bins=np.flatnonzero(x[0] != y[0]).tolist(),
        ),
        [
            Path(__file__),
            Path(em.__file__),
            Path(f.sim.marker.__file__),
            Path(f.__file__),
            f.SOURCE,
            m.FIXTURE,
        ],
    )
    print(measured, ideal)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
