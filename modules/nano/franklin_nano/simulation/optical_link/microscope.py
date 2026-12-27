"""Widefield fluorescence microscope: vectorial optics, sCMOS camera, analysis.

The renderer and the analysis share the optical model but nothing else. The
analysis sees only camera counts, so it runs unchanged on a real recording.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import pi

import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import gaussian_filter, maximum_filter, shift
from scipy.optimize import least_squares
from scipy.special import j0, j1, jv

from .device import require_integer


@dataclass(frozen=True)
class Microscope:
    """SI inputs. Positions are (x, y, z) in the sample, z along the optical axis."""

    numerical_aperture: float
    magnification: float
    immersion_index: float
    sample_index: float
    interface_distance_m: float
    focus_offset_m: float
    emission_wavelength_m: float
    emission_fwhm_m: float
    optical_transmission: float
    pixel_pitch_m: float
    camera_rows: int
    camera_columns: int
    exposure_s: float
    frame_period_s: float
    line_time_s: float
    quantum_efficiency: float
    read_noise_e: float
    dark_current_e_s: float
    gain_e_adu: float
    full_well_e: float
    offset_adu: float
    bit_depth: int
    pixel_gain_spread: float
    background_e_px_s: float
    command_leak_e_px_s: float
    autofluorescence_photons_s_um3: float
    drift_rms_m: float

    def __post_init__(self):
        values = {name: getattr(self, name) for name in self.__dataclass_fields__}
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if name != "focus_offset_m" and value < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("numerical_aperture", "magnification", "emission_wavelength_m", "pixel_pitch_m",
                     "exposure_s", "frame_period_s", "gain_e_adu", "full_well_e"):
            if values[name] <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("optical_transmission", "quantum_efficiency"):
            if values[name] > 1:
                raise ValueError(f"{name} must be a fraction in [0, 1]")
        for name in ("camera_rows", "camera_columns"):
            require_integer(name, values[name], 16)
            if values[name] > 512:
                raise ValueError(f"{name} must be at most 512")
        require_integer("bit_depth", self.bit_depth, 8)
        if self.bit_depth > 16:
            raise ValueError("bit_depth must be at most 16")
        if self.numerical_aperture >= min(self.immersion_index, self.sample_index):
            raise ValueError("numerical_aperture must be below both refractive indices")
        if self.emission_fwhm_m >= self.emission_wavelength_m / 2:
            raise ValueError("emission_fwhm_m must be under half the emission wavelength")
        if self.frame_period_s < max(self.exposure_s, self.readout_s) * (1 - 1e-9):
            raise ValueError(
                f"frame_period_s must cover the exposure and the {self.readout_s * 1e6:.0f} µs row readout")

    @property
    def readout_s(self):
        return self.camera_rows * self.line_time_s

    @property
    def pixel_m(self):
        """Pixel size in the sample."""
        return self.pixel_pitch_m / self.magnification

    @property
    def collection(self):
        """Fraction of isotropic emission entering the objective."""
        return (1 - np.sqrt(1 - (self.numerical_aperture / self.sample_index) ** 2)) / 2

    @property
    def electrons_per_photon(self):
        return self.collection * self.optical_transmission * self.quantum_efficiency

    # ---------------------------------------------------------------- optics
    @cached_property
    def radius_m(self):
        extent = np.hypot(self.camera_rows, self.camera_columns) * self.pixel_m
        # Resolve the bright core finely and the faint outer rings at λ/15.
        core = np.arange(0, 1.5e-6, self.emission_wavelength_m / 50)
        return np.r_[core, np.arange(1.5e-6, 1.5 * extent + 2e-6, self.emission_wavelength_m / 15)]

    @cached_property
    def _pupil(self):
        """Debye integrals for a freely rotating dipole, per emission wavelength."""
        theta_max = np.arcsin(self.numerical_aperture / self.sample_index)
        node, weight = np.polynomial.legendre.leggauss(
            100 + int(4 * self.radius_m[-1] / self.emission_wavelength_m * self.numerical_aperture))
        theta, weight = theta_max * (node + 1) / 2, theta_max * weight / 2
        cos, sin = np.cos(theta), np.sin(theta)
        amplitudes = np.array([(1 + cos) / 2, sin, (1 - cos) / 2]) / np.sqrt(cos)
        sigma = self.emission_fwhm_m / 2.3548
        offsets = np.array([-1.5, -0.75, 0, 0.75, 1.5]) if sigma else np.zeros(1)
        share = np.exp(-offsets**2 / 2)
        channels = []
        for wavelength, fraction in zip(self.emission_wavelength_m + sigma * offsets, share / share.sum()):
            k0 = 2 * pi / wavelength
            k = k0 * self.sample_index
            measure = k**2 * sin * cos * weight
            power = 2 * pi * np.sum((2 * amplitudes[0]**2 + amplitudes[1]**2 + 2 * amplitudes[2]**2) * measure)
            argument = np.outer(self.radius_m, k * sin)
            kernels = [bessel * amplitude * measure for bessel, amplitude in
                       zip((j0(argument), j1(argument), jv(2, argument)), amplitudes)]
            immersion_cos = np.sqrt(1 - (self.sample_index * sin / self.immersion_index) ** 2)
            channels.append((fraction / power, k * cos, k0 * self.immersion_index * immersion_cos, kernels))
        return channels

    def psf(self, z_m):
        """Radial PSF per m² at one or more source heights: (height, radius). Integrates to one."""
        depth = np.atleast_1d(z_m) + self.interface_distance_m
        focus = self.focus_offset_m + self.interface_distance_m
        total = 0
        for scale, sample_phase, immersion_phase, kernels in self._pupil:
            phase = np.outer(sample_phase, depth) - (focus * immersion_phase)[:, None]
            cos, sin = np.cos(phase), np.sin(phase)
            i0, i1, i2 = ((kernel @ cos) ** 2 + (kernel @ sin) ** 2 for kernel in kernels)
            total = total + scale * (2 * i0 + i1 + 2 * i2)
        return total.T

    def particle_profile(self, z_m, diameter_m):
        """PSF averaged over reporters spread evenly on a sphere's surface."""
        cosines, weights = np.polynomial.legendre.leggauss(6)
        azimuth = (np.arange(8) + 0.5) * pi / 8
        total = np.zeros_like(self.radius_m)
        profiles = self.psf(z_m + diameter_m / 2 * cosines)
        for cosine, weight, profile in zip(cosines, weights / 2, profiles):
            ring = diameter_m / 2 * np.sqrt(1 - cosine**2)
            r = self.radius_m[:, None]
            distance = np.sqrt(np.maximum(r**2 + ring**2 + 2 * r * ring * np.cos(azimuth), 0))
            total += weight * np.interp(distance, self.radius_m, profile).mean(axis=1)
        return total

    def spot(self, x_m, y_m, profile, *, shape=None, oversample=3):
        """Integrate a radial profile over camera pixels centred on the optical axis."""
        rows, columns = shape or (self.camera_rows, self.camera_columns)
        step = 1 / oversample
        axis = lambda n: ((np.arange(n * oversample) + 0.5) * step - n / 2) * self.pixel_m
        distance = np.hypot(axis(columns)[None, :] - x_m, axis(rows)[:, None] - y_m)
        values = np.interp(distance, self.radius_m, profile, right=0)
        return values.reshape(rows, oversample, columns, oversample).mean(axis=(1, 3)) * self.pixel_m**2

    def haze(self, capsules):
        """Out-of-focus autofluorescence of the cell volume, in electrons per pixel per second.

        Each capsule is (start, end, radius) in metres. A sphere has equal ends.
        """
        if not self.autofluorescence_photons_s_um3:
            return np.zeros((self.camera_rows, self.camera_columns))
        reach = max(np.abs(np.r_[a, b]).max() + radius for a, b, radius in capsules)
        size = int(2 * np.ceil(reach / self.pixel_m)) + 2
        rows, columns = (max(size, n + n % 2) for n in (self.camera_rows, self.camera_columns))
        # Preserve half-pixel alignment when cropping back to the camera.
        rows += (rows - self.camera_rows) % 2
        columns += (columns - self.camera_columns) % 2
        dz = 0.1e-6
        low = min(min(a[2], b[2]) - radius for a, b, radius in capsules)
        high = max(max(a[2], b[2]) + radius for a, b, radius in capsules)
        y = (np.arange(rows) + 0.5 - rows / 2) * self.pixel_m
        x = (np.arange(columns) + 0.5 - columns / 2) * self.pixel_m
        kernel_shape = (2 * self.camera_rows + 1, 2 * self.camera_columns + 1)
        transform = [next_fast_len(a + b) for a, b in zip((rows, columns), kernel_shape)]
        total = 0
        heights = np.arange(low + dz / 2, high, dz)
        for z, profile in zip(heights, self.psf(heights)):
            points = np.stack(np.broadcast_arrays(x[None, :], y[:, None], z), axis=-1)
            inside = np.zeros((rows, columns), dtype=bool)
            for a, b, radius in capsules:
                a, axis = np.asarray(a), np.asarray(b) - np.asarray(a)
                along = np.clip((points - a) @ axis / max(axis @ axis, 1e-30), 0, 1)
                inside |= np.linalg.norm(points - a - along[..., None] * axis, axis=-1) <= radius
            if inside.any():
                kernel = self.spot(0, 0, profile, shape=kernel_shape, oversample=1)
                total = total + rfft2(inside, transform) * rfft2(kernel, transform)
        image = irfft2(total, transform)
        top = kernel_shape[0] // 2 + (rows - self.camera_rows) // 2
        left = kernel_shape[1] // 2 + (columns - self.camera_columns) // 2
        image = image[top:top + self.camera_rows, left:left + self.camera_columns]
        voxel_um3 = self.pixel_m**2 * dz * 1e18
        return np.maximum(image, 0) * voxel_um3 * self.autofluorescence_photons_s_um3 * self.electrons_per_photon

    # ---------------------------------------------------------------- camera
    def frame_count(self, duration_s):
        return int(np.floor((duration_s - self.exposure_s - self.readout_s) / self.frame_period_s + 1e-9)) + 1

    def expose(self, rate_per_step, dt_s):
        """Integrate traces (site, step) over each rolling-shutter row: (site, frame, row)."""
        rate_per_step = np.atleast_2d(rate_per_step)
        edges = np.arange(rate_per_step.shape[1] + 1) * dt_s
        start = (np.arange(self.frame_count(edges[-1]))[:, None] * self.frame_period_s
                 + np.arange(self.camera_rows) * self.line_time_s)
        cumulative = np.pad(np.cumsum(rate_per_step, axis=1), ((0, 0), (1, 0)))
        return np.array([np.interp(start + self.exposure_s, edges, c) - np.interp(start, edges, c)
                         for c in cumulative])

    def digitise(self, expected_e, rng, pixel_gain):
        """Shot noise, well saturation, read noise, conversion gain and ADC."""
        electrons = np.minimum(rng.poisson(expected_e), self.full_well_e)
        electrons = electrons * pixel_gain + (
            self.read_noise_e * rng.standard_normal(expected_e.shape, dtype=np.float32))
        counts = np.rint(electrons / self.gain_e_adu + self.offset_adu)
        return np.clip(counts, 0, 2**self.bit_depth - 1).astype(np.uint16)

    def record(self, exposed, templates, haze_e, uniform_e, survival, *, trials, seed):
        """Record repeated trials: (trial, frame, row, column) counts.

        ``exposed`` is photons per (site, frame, row), ``templates`` electrons
        per photon for each site, ``haze_e`` the cell glow per frame, and
        ``uniform_e`` light that does not move with the sample.
        """
        pixel_gain = np.random.default_rng([seed, 1]).normal(
            1, self.pixel_gain_spread, (self.camera_rows, self.camera_columns))
        sample = np.concatenate([templates, haze_e[None]])
        movie = np.empty((trials, *exposed.shape[1:], self.camera_columns), np.uint16)

        def run(trial):
            rng = np.random.default_rng([seed, 2, trial])
            drift = rng.normal(0, self.drift_rms_m / self.pixel_m, 2)
            # The sample moves; the sensor rows and their timing do not.
            *moved, haze = np.maximum(shift(sample, (0, *drift), order=3, mode="nearest"), 0)
            expected = haze + uniform_e
            for photons, template in zip(exposed, moved):
                expected = expected + survival**trial * photons[:, :, None] * template
            movie[trial] = self.digitise(expected, rng, pixel_gain)

        with ThreadPoolExecutor() as pool:
            list(pool.map(run, range(trials)))
        return movie

    # -------------------------------------------------------------- analysis
    def flux_covariance(self, templates, variance):
        """Least-squares estimator and covariance for template amplitudes plus background."""
        design = np.vstack([templates.reshape(len(templates), -1), np.ones(variance.size)])
        weighted = design / variance.ravel()
        covariance = np.linalg.inv(weighted @ design.T)
        return covariance @ weighted, covariance

    @lru_cache(maxsize=2)
    def _focus_table(self, diameter_m):
        heights = self.focus_offset_m + np.linspace(-1e-6, 1e-6, 21)
        return heights, np.array([self.particle_profile(z, diameter_m) for z in heights])

    def locate(self, image_e, *, emitters, diameter_m, frames):
        """Find particles in a mean image and split them into two cells along x."""
        width = 0.25 * self.emission_wavelength_m / self.numerical_aperture / self.pixel_m
        contrast = gaussian_filter(image_e, width) - gaussian_filter(image_e, 5 * width)
        peaks = (contrast == maximum_filter(contrast, size=max(3, int(4 * width) | 1)))
        noise = np.sqrt((np.median(image_e) + self.read_noise_e**2) / frames)
        peaks &= contrast > 5 * noise / (2 * np.sqrt(pi) * width)
        margin = int(np.ceil(2 * width))
        peaks[:margin] = peaks[-margin:] = False
        peaks[:, :margin] = peaks[:, -margin:] = False
        row, column = np.nonzero(peaks)
        brightest = np.argsort(contrast[row, column])[::-1][:emitters]
        if len(brightest) < 2:
            raise ValueError("Fewer than two particles stand out from the background in this recording")
        x = (column[brightest] + 0.5 - self.camera_columns / 2) * self.pixel_m
        y = (row[brightest] + 0.5 - self.camera_rows / 2) * self.pixel_m
        heights, table = self._focus_table(diameter_m)
        sigma = np.sqrt((np.maximum(image_e, 0) + self.read_noise_e**2) / frames)
        columns_px, rows_px = np.meshgrid(np.linspace(-1, 1, self.camera_columns),
                                          np.linspace(-1, 1, self.camera_rows))
        plane = np.array([np.ones_like(rows_px), rows_px, columns_px])
        # The cell's own glow is broad compared with a particle.
        glow = [np.exp(-((columns_px * self.camera_columns - 2 * cx / self.pixel_m)**2
                         + (rows_px * self.camera_rows - 2 * cy / self.pixel_m)**2)
                       * (self.pixel_m / 2)**2 / (2 * (1.2e-6)**2))
                for cx, cy in self._cell_centres(x, y)]
        background = np.concatenate([plane, glow])

        # The fit moves one particle at a time, so most spots repeat.
        @lru_cache(maxsize=64)
        def particle(x_um, y_um, index, mix):
            profile = (1 - mix) * table[index] + mix * table[index + 1]
            return self.spot(x_um * 1e-6, y_um * 1e-6, profile)

        def fit(parameters):
            xs, ys = parameters[:len(x)], parameters[len(x):-1]
            position = np.clip(parameters[-1] * 1e-6, heights[0], heights[-1])
            index = np.clip(np.searchsorted(heights, position) - 1, 0, len(heights) - 2)
            mix = (position - heights[index]) / (heights[index + 1] - heights[index])
            spots = np.array([particle(a, b, index, mix) for a, b in zip(xs, ys)])
            basis = np.concatenate([spots, background]).reshape(len(spots) + len(background), -1)
            scaled = basis / sigma.ravel()
            amplitude = np.linalg.lstsq(scaled @ scaled.T, scaled @ (image_e / sigma).ravel(), rcond=None)[0]
            return spots, amplitude, ((amplitude @ basis).reshape(image_e.shape) - image_e) / sigma

        # Start off the focal plane, where the defocus derivative vanishes.
        start = np.r_[x, y, self.focus_offset_m + 0.1e-6] * 1e6
        solution = least_squares(lambda p: fit(p)[2].ravel(), start, diff_step=1e-3, x_scale=0.05, max_nfev=30)
        spots, amplitude, residual = fit(solution.x)
        flux = np.maximum(amplitude[:len(x)], 0)
        x, y = solution.x[:len(x)] * 1e-6, solution.x[len(x):-1] * 1e-6
        cell = self._cell_labels(x)
        templates = np.array([np.tensordot(flux[cell == i], spots[cell == i], 1) for i in (0, 1)])
        if np.any(templates.sum(axis=(1, 2)) <= 0):
            raise ValueError("One cell has no measurable particle signal")
        normalised = templates / templates.sum(axis=(1, 2), keepdims=True)
        degrees = image_e.size - len(solution.x) - len(amplitude)
        return {
            "x_m": x, "y_m": y, "flux_e": flux, "cell": cell, "templates": normalised,
            "cell_flux_e": templates.sum(axis=(1, 2)),
            "reduced_chi2": float(np.sum(residual**2) / degrees),
        }

    @staticmethod
    def _cell_labels(x):
        ordered = np.sort(x)
        gap = np.argmax(np.diff(ordered))
        return (x > (ordered[gap] + ordered[gap + 1]) / 2).astype(int)

    def _cell_centres(self, x, y):
        cell = self._cell_labels(x)
        return [(x[cell == i].mean(), y[cell == i].mean()) for i in (0, 1)]

    def analyse(self, movie_adu, *, predicted, reference, emitters, diameter_m):
        """Fit the predicted response to camera counts (trial, frame, row, column).

        The log ratio of the two cells cancels shared excitation and bleaching.
        ``predicted`` is its expected voltage-driven change and ``reference``
        its expected value with no actuator. Response 1 matches the prediction
        and 0 means no effect. Uncertainty comes from the spread between trials.
        """
        movie = np.asarray(movie_adu)
        trials, frames = movie.shape[:2]
        if movie.shape[1:] != (len(predicted), self.camera_rows, self.camera_columns):
            raise ValueError(f"Recording is {movie.shape[1:]}, bench file describes "
                             f"{(len(predicted), self.camera_rows, self.camera_columns)} per trial")
        if trials < 3:
            raise ValueError("At least three trials are needed to estimate uncertainty")
        ceiling = min(2**self.bit_depth - 1, self.offset_adu + self.full_well_e / self.gain_e_adu)
        saturated = float(np.mean(movie >= ceiling - 1))
        images = (movie.mean(axis=1) - self.offset_adu) * self.gain_e_adu
        mean = images.mean(axis=0)
        moves = np.zeros((trials, 2))
        for _ in range(2):
            # Register trials with a linear step against the current mean image.
            gradient = np.array(np.gradient(gaussian_filter(mean, 1))).reshape(2, -1)
            weight = gradient / (np.maximum(mean, 0) + self.read_noise_e**2).ravel()
            solve = np.linalg.solve(weight @ gradient.T, weight)
            registered = np.array([shift(image, -move, order=1, mode="nearest")
                                   for image, move in zip(images, moves)])
            moves -= (registered - mean).reshape(trials, -1) @ solve.T
            moves -= moves.mean(axis=0)
            mean = np.mean([shift(image, -move, order=3, mode="nearest")
                            for image, move in zip(images, moves)], axis=0)
        found = self.locate(mean, emitters=emitters, diameter_m=diameter_m, frames=trials * frames)
        variance = np.maximum(mean, 0) + self.read_noise_e**2
        # Everything static, including cell glow, is removed before the frame fit.
        static = mean - np.tensordot(found["cell_flux_e"], found["templates"], 1)
        ratios, fluxes = np.empty((trials, frames)), np.empty((trials, 2, frames))
        for trial in range(trials):
            templates = np.array([shift(t, moves[trial], order=3, mode="nearest") for t in found["templates"]])
            estimator, covariance = self.flux_covariance(templates, variance)
            still = shift(static, moves[trial], order=3, mode="nearest").ravel()
            data = (movie[trial].reshape(frames, -1).astype(float) - self.offset_adu) * self.gain_e_adu - still
            fluxes[trial] = estimator[:2] @ data.T
            # Linearise about the trial mean, which stays unbiased at low counts.
            base = fluxes[trial].mean(axis=1)
            if np.any(base <= 0):
                raise ValueError(f"Trial {trial + 1} has no net signal in one cell")
            relative = fluxes[trial] / base[:, None]
            ratios[trial] = relative[0] - relative[1]
        slope = predicted - predicted.mean()
        offset = reference - reference.mean()
        power = slope @ slope
        if not power:
            raise ValueError("The bench predicts no response, so there is nothing to fit")
        response = (ratios - offset) @ slope / power
        error = response.std(ddof=1) / np.sqrt(trials)
        average = (ratios - offset).mean(axis=0)
        return {
            "response": float(response.mean()), "response_error": float(error),
            "sigma": float(response.mean() / error), "single_trial_error": float(response.std(ddof=1)),
            "trace": average, "trace_error": ratios.std(axis=0, ddof=1) / np.sqrt(trials),
            "electrons_per_frame": fluxes.mean(axis=(0, 2)), "saturated_fraction": saturated,
            "drift_rms_m": float(moves.std() * self.pixel_m), "particles": found,
            "mean_image_e": mean,
        }

    def predicted_error(self, signal, static, predicted):
        """Single-trial response error expected from photon and camera noise alone."""
        frames = signal.shape[1]
        flux = signal.sum(axis=(2, 3))
        templates = signal.mean(axis=1) / flux.mean(axis=1)[:, None, None]
        slope = predicted - predicted.mean()
        variance = np.empty(frames)
        for frame in range(frames):
            noise = signal[:, frame].sum(axis=0) + static[frame] + self.read_noise_e**2 + self.gain_e_adu**2 / 12
            _, covariance = self.flux_covariance(templates, noise)
            weight = np.array([1, -1]) / flux.mean(axis=1)
            variance[frame] = weight @ covariance[:2, :2] @ weight
        return float(np.sqrt(np.sum(slope**2 * variance)) / (slope @ slope))
