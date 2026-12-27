"""Time-domain and spectral models for synthetic fluorescence experiments."""

import numpy as np
from scipy.constants import physical_constants
from scipy.linalg import expm
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import xlogy

from ..photophysics.transfer import fret_efficiency


def fluorescence_pulses(pump_rate_s, dt_s, *, radiative_s, nonradiative_s, bleach_s):
    """Propagate ground/excited populations with piecewise-constant excitation."""
    pump = np.asarray(pump_rate_s, dtype=float)
    if (pump.ndim != 1 or not np.isfinite(pump).all() or np.any(pump < 0) or dt_s <= 0
            or min(radiative_s, nonradiative_s, bleach_s) < 0):
        raise ValueError("Invalid excitation rates or time step")
    state = np.array([1.0, 0.0, 0.0])
    results = []
    transitions = {}
    for rate in pump:
        if rate not in transitions:
            generator = np.array([[-rate, radiative_s + nonradiative_s, 0],
                                  [rate, -radiative_s - nonradiative_s - bleach_s, 0],
                                  [0, radiative_s, 0]])
            transitions[rate] = expm(generator * dt_s)
        previous_emitted = state[2]
        state = transitions[rate] @ state
        results.append((state[1], 1 - state[0] - state[1], state[2] - previous_emitted))
    excited, bleached, emitted = np.asarray(results).T
    return {"excited_fraction": excited, "bleached_fraction": bleached, "emitted_per_site": emitted}


def calibrated_transduction(signal, *, calibration_input, calibration_fraction, baseline_photons):
    """Interpolate supplied calibration and flag samples outside its support."""
    x = np.asarray(calibration_input, dtype=float)
    y = np.asarray(calibration_fraction, dtype=float)
    signals = np.asarray(signal, dtype=float)
    if (x.ndim != 1 or len(x) < 2 or x.shape != y.shape or not np.all(np.diff(x) > 0)
            or not all(np.isfinite(a).all() for a in (x, y, signals))
            or np.any(y < -1) or baseline_photons < 0):
        raise ValueError("Require ordered finite calibration and nonnegative predicted photon counts")
    return {"photons": baseline_photons * (1 + np.interp(signals, x, y)),
            "outside_calibration": (signals < x[0]) | (signals > x[-1])}


def nv_resonance(detuning_hz, *, contrast, linewidth_hz, photon_rate_hz):
    """Single Lorentzian ODMR line and photon-shot-noise sensitivity."""
    if not 0 < contrast < 1 or min(linewidth_hz, photon_rate_hz) <= 0:
        raise ValueError("Require positive ODMR linewidth, photon rate and fractional contrast")
    detuning = np.asarray(detuning_hz, dtype=float)
    electron_gamma_hz_t = abs(physical_constants["electron gyromag. ratio over 2 pi"][0]) * 1e6
    normalized = 1 - contrast / (1 + (2 * detuning / linewidth_hz)**2)
    sensitivity = 4 * linewidth_hz / (3 * np.sqrt(3) * contrast * electron_gamma_hz_t * np.sqrt(photon_rate_hz))
    return {"relative_fluorescence": normalized, "sensitivity_t_per_sqrt_hz": float(sensitivity)}


def excitation_network(transfer_s, radiative_s, quencher_s, times_s, *, initial_site=0):
    """One-excitation master equation with transfer, emission, and loss."""
    transfer = np.asarray(transfer_s, dtype=float)
    radiative, quencher = (np.asarray(v, dtype=float) for v in (radiative_s, quencher_s))
    sites = len(radiative)
    if (transfer.shape != (sites, sites) or quencher.shape != (sites,)
            or np.any(np.diag(transfer)) or any(np.any(a < 0) for a in (transfer, radiative, quencher))
            or not 0 <= initial_site < sites or np.any(np.asarray(times_s) < 0)):
        raise ValueError("Invalid excitation network")
    generator = np.zeros((sites + 2, sites + 2))
    generator[:sites, :sites] = transfer.T - np.diag(transfer.sum(axis=1) + radiative + quencher)
    generator[sites, :sites] = radiative
    generator[sites + 1, :sites] = quencher
    trace = np.array([expm(generator * time)[:, initial_site] for time in times_s])
    return {"populations": trace[:, :sites], "emitted_fraction": trace[:, sites],
            "quenched_fraction": trace[:, sites + 1]}


def shell_quenching(spacing_m, *, radiative_s, intrinsic_loss_s, reference_gap_m,
                    reference_transfer_s, distance_exponent):
    """Calibratable shell loss law, for a declared gap and fitted exponent."""
    gap = np.asarray(spacing_m, dtype=float)
    if (np.any(gap <= 0) or min(radiative_s, reference_gap_m, distance_exponent) <= 0
            or min(intrinsic_loss_s, reference_transfer_s) < 0):
        raise ValueError("Invalid quenching calibration")
    loss = reference_transfer_s * (reference_gap_m / gap)**distance_exponent
    lifetime = 1 / (radiative_s + intrinsic_loss_s + loss)
    return {"lifetime_s": lifetime, "quantum_yield": radiative_s * lifetime}


def scaffold_fret(*, spacing_nm, displacement_cov_nm2, angular_sigma_rad, forster_nm, samples, seed):
    """Sample a reduced scaffold displacement model and independent dye rotations."""
    rng = np.random.default_rng(seed)
    if spacing_nm <= 0 or forster_nm <= 0 or angular_sigma_rad < 0 or samples < 1:
        raise ValueError("Invalid scaffold ensemble")
    separation = rng.multivariate_normal([spacing_nm, 0, 0], displacement_cov_nm2, samples, check_valid="raise")
    distance = np.linalg.norm(separation, axis=1)
    orientation = separation / np.maximum(distance, 1e-12)[:, None]
    angles = rng.normal(np.pi / 2, angular_sigma_rad, (2, samples))
    donor, acceptor = (np.column_stack((np.cos(a), np.sin(a), np.zeros(samples))) for a in angles)
    kappa = (donor * acceptor).sum(axis=1) - 3 * (donor * orientation).sum(axis=1) * (acceptor * orientation).sum(axis=1)
    effective_radius = forster_nm * (np.maximum(kappa**2, 1e-24) / (2 / 3))**(1 / 6)
    return {"distance_nm": distance, "orientation_factor": kappa**2,
            "efficiency": fret_efficiency(distance, effective_radius), "seed": seed}


def lifetime_expected(dt_s, bins, lifetimes_s, amplitudes, background_per_bin, irf_sigma_s):
    time = np.arange(bins) * dt_s
    expected = np.zeros(bins)
    for lifetime, amplitude in zip(lifetimes_s, amplitudes, strict=True):
        decay = np.exp(-time / lifetime) * -np.expm1(-dt_s / lifetime)
        expected += amplitude * decay
    if irf_sigma_s:
        expected = gaussian_filter1d(expected, irf_sigma_s / dt_s, mode="constant")
    return expected + background_per_bin


def fit_lifetime(counts, *, dt_s, donor_only_s, irf_sigma_s, direct_template=None):
    """Poisson fit for donor-only versus donor-plus-shortened lifetime."""
    counts = np.asarray(counts, dtype=float)
    direct = np.zeros_like(counts) if direct_template is None else np.asarray(direct_template, dtype=float)
    if (counts.ndim != 1 or len(counts) < 8 or direct.shape != counts.shape
            or np.any(counts < 0) or np.any(direct < 0)
            or min(dt_s, donor_only_s) <= 0 or irf_sigma_s < 0):
        raise ValueError("Invalid lifetime fit inputs")
    total = max(1.0, counts.sum())

    def evaluate(p, two):
        lifetime = donor_only_s * p[0]
        amplitudes = (total * p[1], total * p[2] if two else 0)
        expected = lifetime_expected(dt_s, len(counts), (donor_only_s, lifetime), amplitudes,
                                     p[3], irf_sigma_s) + total * p[4] * direct
        return expected

    def objective(p, two):
        expected = evaluate(p, two)
        return float(np.sum(expected - xlogy(counts, np.maximum(expected, 1e-12))))

    upper_background = max(1, counts.max())
    fit_bounds = [(0.05, 0.999), (0, 2), (0, 2), (0, upper_background), (0, 2 if direct.any() else 0)]
    alternative = minimize(objective, [0.5, 0.45, 0.45, 1, 0], args=(True,), bounds=fit_bounds)
    null_bounds = [(0.5, 0.5), (0, 2), (0, 0), (0, upper_background), fit_bounds[-1]]
    null = minimize(objective, [0.5, 0.9, 0, 1, 0], args=(False,), bounds=null_bounds)
    if not alternative.success or not null.success:
        raise ValueError("Lifetime optimization did not converge")
    return {"short_lifetime_s": float(alternative.x[0] * donor_only_s),
            "null_expected": evaluate(null.x, False), "mixture_expected": evaluate(alternative.x, True),
            "delta_aic": float(2 * (null.fun - alternative.fun) - 4)}
