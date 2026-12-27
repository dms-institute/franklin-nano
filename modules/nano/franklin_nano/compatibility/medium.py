"""Pure liquid water absorption for a homogeneous optical bench.

The tabulation supports screening at room temperature. It excludes dissolved
absorbers, interfaces, scattering, and changes in the reporter quantum yield.
Use the path length traversed by the light, separately for each wavelength.
"""

import math
from bisect import bisect_left

from .optical import Finding

# Selected pure-water coefficients in m^-1 at wavelengths in nm.
# 400–700 nm: NASA/TM-2003-211621 Rev. 4 Vol. IV, corrected Table 1.1,
# Pope & Fry measurements. https://oceandata.sci.gsfc.nasa.gov/files/resources/docs/technical/volivch1err1.pdf
_VISIBLE = (
    (400, 0.00663),
    (415, 0.00444),
    (430, 0.00495),
    (440, 0.00635),
    (450, 0.00922),
    (470, 0.0106),
    (485, 0.0136),
    (490, 0.0150),
    (500, 0.0204),
    (515, 0.0396),
    (530, 0.0434),
    (535, 0.0452),
    (550, 0.0565),
    (570, 0.0695),
    (580, 0.0896),
    (600, 0.2224),
    (610, 0.2644),
    (640, 0.3108),
    (660, 0.410),
    (680, 0.465),
    (700, 0.624),
)
# Beyond 700 nm: Vision Research 37 (1997), 249–253, Table 1. The source
# reports log10(a / m^-1). https://pure.uva.nl/ws/files/2152918/2136_22089y.pdf
_LONG_WAVE_LOG10 = (
    (720, 0.068),
    (740, 0.377),
    (760, 0.407),
    (800, 0.316),
    (810, 0.315),
    (840, 0.555),
    (880, 0.723),
    (920, 0.933),
    (950, 1.521),
    (970, 1.653),
    (1000, 1.559),
    (1050, 1.136),
    (1100, 1.233),
    (1140, 1.787),
    (1170, 1.993),
    (1200, 2.011),
    (1260, 1.944),
    (1300, 2.031),
)
_SPECTRUM = _VISIBLE + tuple((nm, 10**value) for nm, value in _LONG_WAVE_LOG10)


def water_absorption_per_m(wavelength_nm: float) -> float:
    """Estimate the intensity absorption coefficient by log-linear interpolation.

    Sparse anchors approximate broad bands. No extrapolation, temperature
    correction or interpolation uncertainty estimate is available.
    """
    if not _SPECTRUM[0][0] <= wavelength_nm <= _SPECTRUM[-1][0]:
        raise ValueError("Water absorption requires a wavelength in [400, 1300] nm")
    index = bisect_left(_SPECTRUM, (wavelength_nm,))
    hi, a_hi = _SPECTRUM[index]
    if hi == wavelength_nm:
        return a_hi
    lo, a_lo = _SPECTRUM[index - 1]
    weight = (wavelength_nm - lo) / (hi - lo)
    return a_lo * (a_hi / a_lo) ** weight


def water_penetration_depth_m(wavelength_nm: float) -> float:
    """Absorption-only path length to 1/e of incident intensity, in metres."""
    return 1.0 / water_absorption_per_m(wavelength_nm)


def _optical_depth(wavelength_nm: float, path_length_m: float) -> float:
    if not math.isfinite(path_length_m) or path_length_m < 0:
        raise ValueError("Optical path length must be finite and nonnegative")
    return water_absorption_per_m(wavelength_nm) * path_length_m


def water_transmission(*, wavelength_nm: float, path_length_m: float) -> float:
    """Beer–Lambert single-pass intensity fraction through pure water."""
    return math.exp(-_optical_depth(wavelength_nm, path_length_m))


def check_water_path(
    *,
    wavelength_nm: float,
    path_length_mm: float,
    max_loss: float = 0.10,
) -> Finding:
    """Compare the estimated fraction absorbed against a fractional limit."""
    if not 0 <= max_loss <= 1:
        raise ValueError("max_loss must be a fraction in [0, 1]")
    loss = -math.expm1(-_optical_depth(wavelength_nm, path_length_mm * 1e-3))
    return Finding(
        check="water_absorption",
        passed=loss <= max_loss,
        detail=(
            f"Estimated pure-water absorption loss {loss:.4%} over {path_length_mm:g} mm "
            f"at {wavelength_nm:g} nm. Scattering and dissolved absorbers excluded."
        ),
        measured=loss,
        required=max_loss,
    )


def check_oh_quenching(*, wavelength_nm: float, encapsulated: bool = False) -> Finding:
    """Flag an exposed near-infrared emitter for a separate O–H quenching check.

    The metric is a binary design flag. The 780 nm division is a conventional
    spectral band boundary, not a physical onset. Encapsulation declares
    isolation in this screen. Quantifying quenching or verifying isolation
    requires emitter-specific measurements.
    """
    if not math.isfinite(wavelength_nm) or wavelength_nm <= 0:
        raise ValueError("Wavelength must be finite and positive")
    if not isinstance(encapsulated, bool):
        raise ValueError("encapsulated must be a boolean")
    exposed_ir = wavelength_nm >= 780 and not encapsulated
    return Finding(
        check="oh_quenching",
        passed=not exposed_ir,
        detail=(
            f"Exposed infrared emitter flag at {wavelength_nm:g} nm, "
            f"encapsulation declared {encapsulated}. Quenching loss and coating "
            "effectiveness are unmeasured."
        ),
        measured=float(exposed_ir),
        required=0.0,
    )


def tissue_effective_attenuation_per_m(*, mu_a_per_m: float, mu_s_prime_per_m: float) -> float:
    """Diffusion-approximation effective attenuation: sqrt(3 * mu_a * (mu_a + mu_s'))."""
    if (
        not math.isfinite(mu_a_per_m)
        or not math.isfinite(mu_s_prime_per_m)
        or mu_a_per_m < 0
        or mu_s_prime_per_m < 0
    ):
        raise ValueError("Absorption and reduced scattering coefficients must be nonnegative")
    return math.sqrt(3.0 * mu_a_per_m * (mu_a_per_m + mu_s_prime_per_m))


def max_depth_for_transmission_mm(
    *, mu_a_per_m: float, mu_s_prime_per_m: float, min_transmission: float
) -> float:
    """Estimated one-way diffusion depth limit (mm) for a minimum transmission fraction."""
    if not math.isfinite(min_transmission) or not 0 < min_transmission < 1:
        raise ValueError("min_transmission must be in (0, 1)")
    mu_eff = tissue_effective_attenuation_per_m(
        mu_a_per_m=mu_a_per_m, mu_s_prime_per_m=mu_s_prime_per_m
    )
    if mu_eff == 0:
        return math.inf
    return (-math.log(min_transmission) / mu_eff) * 1e3


def check_tissue_depth(
    *,
    mu_a_per_m: float,
    mu_s_prime_per_m: float,
    path_length_mm: float,
    max_loss: float = 0.25,
    label: str = "tissue_diffusion_path",
) -> Finding:
    """Screen one-way attenuation in a scattering medium (diffusion estimate)."""
    if not math.isfinite(path_length_mm) or path_length_mm < 0:
        raise ValueError("path_length_mm must be finite and nonnegative")
    if not 0 <= max_loss <= 1:
        raise ValueError("max_loss must be a fraction in [0, 1]")
    mu_eff = tissue_effective_attenuation_per_m(
        mu_a_per_m=mu_a_per_m, mu_s_prime_per_m=mu_s_prime_per_m
    )
    loss = -math.expm1(-mu_eff * path_length_mm * 1e-3)
    return Finding(
        check=label,
        # Round trips through log, mm conversion and expm1 can move an inclusive
        # boundary a few ULPs. Preserve strict rejection at a zero loss budget.
        passed=loss <= max_loss or math.isclose(loss, max_loss, rel_tol=1e-15),
        detail=(
            f"Diffusion-estimate loss {loss:.2%} over {path_length_mm:g} mm "
            f"(mu_a={mu_a_per_m:g} m^-1, mu_s'={mu_s_prime_per_m:g} m^-1, "
            f"mu_eff={mu_eff:.1f} m^-1). Illustrative screening only."
        ),
        measured=loss,
        required=max_loss,
    )
