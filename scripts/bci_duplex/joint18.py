"""Offline joint receiver and inert load replay. No instrument access."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from . import checkout17 as bench
from . import continuous17 as c
from . import isolation17 as iso
from . import matched as m

N = c.CAL + 1024
CLOCK = bench.schedule(bench.IDLE)
SLOTS = (
    "first",
    "second",
    "late",
    "external_gate",
    "pilot",
    "address",
    "pre",
    "local",
    "dummy_high",
    "falling_edge",
    "post",
)
DEVICE = m.temporal.DEVICE
SEED = 180000
HOLD = slice(c.CAL, None)
CHECK = slice(c.TRAIN, c.CAL)


def design(spacing=11e-6, background=1.0, split=0.6):
    b, t = m.design()
    t = replace(
        t, spacing_m=spacing, memory_fraction=split, background_e=t.background_e * background
    )
    return asdict(t), m.optics(b, t)


def schedule():
    rng = np.random.default_rng(SEED)
    return np.concatenate(
        [rng.permutation(np.arange(count) % 4) for count in (c.TRAIN, c.CAL - c.TRAIN, N - c.CAL)]
    )


def timestamps():
    return np.arange(N)[:, None] * CLOCK["period_s"] + np.array(
        [CLOCK["slots_s"][s][0] for s in SLOTS]
    )


def plan(tile):
    return dict(
        tile=tile,
        clock=CLOCK,
        seed=SEED,
        slots=SLOTS,
        code=schedule().tolist(),
        training=c.TRAIN,
        calibration=c.CAL,
        profiles_sha256=m.pc.digest(m.PROFILES),
        physical_validation=False,
        source="plan",
    )


def plan_bytes(tile):
    return (json.dumps(plan(tile), indent=2) + "\n").encode()


def receiver(direct, late, tile):
    """Train only on the first 384 labels. Infer common loss from both direct ports."""
    ref = schedule()[: c.TRAIN]
    bits = np.column_stack((ref & 1, ref >> 1))
    contrast = direct[:, :, 0] - direct[:, :, 1]
    train = contrast[: c.TRAIN]
    hi, lo = (train[bits == v].mean() for v in (0, 1))
    if not hi > lo:
        raise ValueError("Missing direct contrast")
    diff = contrast - (hi + lo) / 2
    valid = (abs(diff) > (hi - lo) / 4).all(1)
    parity = (diff[:, 0] < 0) ^ (diff[:, 1] < 0)
    power = direct.mean((1, 2)) - tile["background_e"]
    if power[: c.TRAIN].mean() <= 0:
        raise ValueError("Missing direct light")
    scale = power / power[: c.TRAIN].mean()
    valid &= (scale >= 0.5) & (scale <= 1.5)
    # Balanced calibration estimates unequal detector gains even when flux changes.
    mean = late[: c.TRAIN].mean(0)
    if (mean <= 0).any():
        raise ValueError("Missing delayed light")
    balance = late[:, 0] - late[:, 1] * (mean[0] / mean[1])
    offset = sum(balance[: c.TRAIN][ref == v].mean() for v in (0, 3)) / 2
    corrected = (balance - offset) / np.clip(scale, 0.5, 1.5)
    span, cut = m.temporal.calibrate(
        np.column_stack((corrected[: c.TRAIN], np.zeros(c.TRAIN))), ref
    )
    drive = DEVICE.half_wave_v * corrected / span
    boundary = (DEVICE.transmission(DEVICE.half_wave_v * cut / span) - DEVICE.floor) / (
        1 - DEVICE.floor
    )
    return drive, boundary, parity, valid


def decode(direct, late, gate, tile):
    drive, boundary, parity, valid = receiver(direct, late, tile)
    decision = (gate < boundary).astype(int)
    truth = np.isin(schedule(), [1, 2]).astype(int)
    check = int((decision[CHECK] == truth[CHECK]).sum())
    calibrated = m.timing.interval(check, c.CAL - c.TRAIN)["lower"] >= 0.75
    expected = (DEVICE.transmission(drive) - DEVICE.floor) / (1 - DEVICE.floor)
    residual = abs(gate - expected)
    consistent = residual <= 0.16
    armed = valid & (abs(gate - boundary) >= 0.12) & (decision == parity) & calibrated & consistent
    armed[: c.CAL] = False
    return (
        decision,
        armed,
        truth,
        dict(
            calibrated=bool(calibrated),
            check_correct=check,
            direct_correct=int(((parity == truth) & valid)[HOLD].sum()),
            optical_correct=int((decision[HOLD] == truth[HOLD]).sum()),
            inconsistent=int((~consistent).sum()),
            peak_drive_v=float(abs(drive).max()),
        ),
    )


def assess(raw, tile, q):
    """Keep all observations, including inhibited and post-alarm transactions."""

    def get(key, *dims):
        x = raw[key]
        if x.shape != (N, *dims) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key}")
        return x.astype(float)

    if not np.array_equal(get("row_id"), np.arange(N)) or not np.array_equal(
        get("code"), schedule()
    ):
        raise ValueError("Wrong trial order")
    if get("dropped").any() or get("clipped").any():
        raise ValueError("Missing or clipped readings")
    times = get("slot_s", len(SLOTS))
    if np.any(abs(times - timestamps()) > c.DT / 2) or np.any(np.diff(times.ravel()) <= 0):
        raise ValueError("Misaligned channel")
    direct, late, gate = get("direct_e", 2, 2), get("late_e", 2), get("gate")
    pilot, local = get("pilot_e", 2, 2), get("local_e", 2, 2)
    pre, post = get("pre_e", 2), get("post_e", 2)
    if (
        any((x >= tile["well_e"]).any() for x in (direct, pilot, local, pre, post))
        or (late >= c.BINS * tile["well_e"]).any()
    ):
        raise ValueError("Detector range exceeded")
    d, armed, truth, metrics = decode(direct, late, gate, tile)
    good, swap = m.route_check.identify(
        pilot, tile["background_e"], tile["leakage_e"], tile["well_e"]
    )
    address = get("address")
    dispatch = get("dispatch")
    if not np.isin([address, dispatch], [-1, 0, 1]).all():
        raise ValueError("Invalid transaction")
    address_ok = address == np.where(armed & good, d ^ swap, -1)
    match = m.guarded.endpoints(local, tile)
    target = d[:, None] == np.arange(2)
    before = m.return_check.confirmed(pre, d, tile)
    after = m.return_check.confirmed(post, d, tile)
    eligible = armed & good & address_ok & before & (match == target).all(1)
    sent = dispatch != -1
    # An actual send can be observed even when the receiver would refuse it.
    requested = dispatch[:, None] == np.arange(2)
    current = get("current_a", 2, 2, iso.BINS)
    active, ambiguous = bench.measure(current.sum(3) * c.DT, q, bench.SD)
    observed = (active | ambiguous).any(1)
    mismatch = (active != requested).any(1) | ambiguous.any(1)
    trip = mismatch | (sent & (~after | ~eligible | (dispatch != d))) | ~address_ok
    clear = np.r_[True, np.logical_and.accumulate(~trip)[:-1]]
    permitted = eligible & clear
    forbidden = sent & (~permitted | (dispatch != d))
    unsent = observed & ~sent
    wrong = (active & (truth[:, None] != np.arange(2))).any(1)
    correct = permitted & sent & ~trip & (d == truth)
    count = int(correct[HOLD].sum())
    # Coverage is a development screen, not a reliability guarantee.
    enough = m.timing.interval(count, N - c.CAL)["lower"] >= 0.95
    return dict(
        **metrics,
        correct=count,
        attempts=N - c.CAL,
        wrong=int(wrong.sum()),
        sent=int(sent.sum()),
        quiet=int((~observed[HOLD]).sum()),
        unresolved=int(ambiguous.any(1).sum()),
        uncommanded=int(unsent.sum()),
        forbidden=int(forbidden.sum()),
        after_alarm=int((~clear & observed).sum()),
        first_alarm_row=int(np.flatnonzero(trip)[0]) if trip.any() else None,
        screen=bool(
            enough and not (trip | wrong | forbidden).any() and not metrics["inconsistent"]
        ),
        physical_validation=False,
        physical_test_ready=False,
    )


def analyse(capture, reference, *, synthetic=False):
    tile, _ = design()
    spec, _, rows = iso.plan()
    manifest = iso.verify(iso.OUT)
    data, cal = capture.read_bytes(), reference.read_bytes()
    evidence = "simulation" if synthetic else "external/unverified"
    with (
        np.load(BytesIO(cal), allow_pickle=False) as base,
        np.load(BytesIO(data), allow_pickle=False) as raw,
    ):
        proof = iso.score(base, spec, rows, manifest, synthetic=synthetic)
        if not proof["screen"]:
            raise ValueError("Isolation reference failed")

        def scalar(obj, key):
            x = obj[key]
            if x.dtype.kind != "U" or x.shape != () or not x.item().strip():
                raise ValueError(f"Invalid {key}")
            return x.item()

        run = scalar(raw, "acquisition_id")
        for key, value in dict(
            fixture_id=proof["fixture_id"], source=evidence, acquisition_id=run
        ).items():
            if scalar(raw, key) != value or scalar(base, key) != value:
                raise ValueError(f"Mismatched {key}")
        links = dict(
            reference_sha256=sha256(cal).hexdigest(),
            plan_sha256=sha256(plan_bytes(tile)).hexdigest(),
        )
        for key, value in links.items():
            if scalar(raw, key) != value:
                raise ValueError(f"Mismatched {key}")
        return dict(
            acquisition_id=run,
            fixture_id=proof["fixture_id"],
            source=evidence,
            raw_sha256=sha256(data).hexdigest(),
            **links,
            **assess(raw, tile, spec["edge_target_c"]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--simulation", action="store_true")
    args = p.parse_args()
    if args.capture and args.reference:
        print(
            json.dumps(analyse(args.capture, args.reference, synthetic=args.simulation), indent=2)
        )
    elif not any((args.capture, args.reference, args.simulation)):
        print(plan_bytes(design()[0]).decode(), end="")
    else:
        p.error("Supply both capture and reference paths")
