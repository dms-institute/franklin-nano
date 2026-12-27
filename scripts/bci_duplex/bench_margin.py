"""Independent paired-event stress test. Hold the source fixed and vary shot noise."""

import json
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link.timing import Reader, interval

from . import bench

ROOT = Path("runs/bci_duplex")


def paired(cfg, plan, source, light, seed):
    rng = np.random.default_rng(seed)
    same, spill = light
    r = Reader(
        np.array(cfg["reference"]),
        cfg["zero"],
        tuple(light),
        cfg["dt_s"],
        cfg["background_e"],
        cfg["read_noise_e"],
    )
    errors = []
    for start in range(0, len(plan), bench.BATCH):
        batch = source[start : start + bench.BATCH]
        leak = batch[:, 2:3] * cfg["leakage_e"]
        q = np.array([[same, spill], [spill, same]]) @ batch[:, :2] + cfg["background_e"] + leak
        monitor = np.broadcast_to(leak * cfg["monitor_ratio"], q.shape)

        def sample(mean):
            adc = rng.poisson(mean)
            if np.max(adc) >= cfg["well_e"]:
                raise ValueError("Clipped")
            return adc + rng.normal(0, cfg["read_noise_e"], mean.shape)

        data = sample(q) - cfg["background_e"] - sample(monitor) / cfg["monitor_ratio"]
        idx = plan[start : start + len(batch)]
        truth = np.column_stack((idx["a_bin"], idx["b_bin"])) * cfg["dt_s"]
        errors.append(r.decode(data) - truth)
    error = np.concatenate(errors)

    # Max error if each independent reference marker may err by up to 2 us.
    # A gap within tolerance necessarily preserves order at a 50 us separation.
    def score(uncertainty):
        valid = (np.abs(error).max(axis=1) + uncertainty <= 25e-6) & (
            np.abs(error[:, 0] - error[:, 1]) + 2 * uncertainty <= 25e-6
        )
        return interval(int(valid.sum()), len(valid))

    return dict(seed=seed, exact=score(0), worst_case=score(2e-6))


def run():
    kit = ROOT / "bench"
    cfg = bench.verify(kit)
    plan = bench.load_plan(kit)
    active = (plan["a_bin"] >= 0) & (plan["b_bin"] >= 0)
    source = np.array([(a, b, g) for i, a, b, g in bench.targets(kit) if active[i]], dtype=float)
    prev = ROOT / "reuse_heldout.json"
    reuse = json.loads(prev.read_bytes())
    budget = {**reuse["runs"], "1.0": reuse["base"]}
    report = dict(
        physical_validation=False,
        schedule_seed=cfg["schedule_seed"],
        marker_uncertainty_s=2e-6,
        manifest_sha256=bench.digest(kit / "manifest.json"),
        reuse_sha256=bench.digest(prev),
        script_sha256=bench.digest(Path(__file__)),
        levels={},
    )
    for scale in ("0.65", "0.8", "1.0"):
        light = budget[scale]["direct_e"]
        rows = [paired(cfg, plan[active], source, light, seed) for seed in range(83001, 83004)]
        report["levels"][scale] = dict(direct_e=light, trials=rows)
        print(scale, [(r["exact"]["count"], r["worst_case"]["count"]) for r in rows], flush=True)
    bench.save(ROOT / "bench_margin.json", report)
    (ROOT / "bench_margin.sha256").write_text(
        bench.digest(ROOT / "bench_margin.json") + "  bench_margin.json\n"
    )


if __name__ == "__main__":
    run()
