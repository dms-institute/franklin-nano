"""Vertical-column thin-film process model on a regular lateral grid."""

import numpy as np
from scipy.ndimage import gaussian_filter


class FilmStack:
    """Layer thickness maps in nm, ordered from an inert base to the exposed surface."""

    def __init__(self, shape, pitch_nm):
        if (
            len(shape) != 2
            or any(type(n) is not int or n < 1 for n in shape)
            or not np.isfinite(pitch_nm)
            or pitch_nm <= 0
        ):
            raise ValueError("Need positive grid dimensions and pitch")
        self.shape = tuple(shape)
        self.pitch_nm = pitch_nm
        self.layers = []
        self.history = []

    def height_nm(self):
        return sum((layer for _, layer in self.layers), np.zeros(self.shape))

    def _dose(self, mask, seconds, blur_nm):
        if not np.isfinite([seconds, blur_nm]).all() or seconds < 0 or blur_nm < 0:
            raise ValueError("Invalid time or blur")
        field = np.ones(self.shape) if mask is None else np.asarray(mask, float)
        if (
            field.shape != self.shape
            or not np.isfinite(field).all()
            or field.min() < 0
            or field.max() > 1
        ):
            raise ValueError("Mask must be a transmission field in [0,1]")
        return seconds * gaussian_filter(field, blur_nm / self.pitch_nm, mode="reflect")

    def deposit(self, material, rate_nm_s, seconds, mask=None, blur_nm=0.0):
        if not material.strip() or not np.isfinite(rate_nm_s) or rate_nm_s < 0:
            raise ValueError("Invalid material or rate")
        thickness = self._dose(mask, seconds, blur_nm) * rate_nm_s
        self.layers.append((material, thickness))
        self.history.append(
            {
                "operation": "deposit",
                "material": material,
                "added_nm3": float(thickness.sum() * self.pitch_nm**2),
            }
        )

    def etch(self, rates_nm_s, seconds, mask=None, blur_nm=0.0):
        remaining = self._dose(mask, seconds, blur_nm)
        for name, _ in self.layers:
            if (
                name not in rates_nm_s
                or not np.isfinite(rates_nm_s[name])
                or rates_nm_s[name] < 0
            ):
                raise ValueError(
                    "Specify every rate explicitly, including zero for an etch stop"
                )
        removed = {}
        for name, layer in reversed(self.layers):
            rate = rates_nm_s[name]
            if rate == 0:
                remaining[layer > 0] = 0
                continue
            loss = np.minimum(layer, rate * remaining)
            layer -= loss
            remaining = np.maximum(0, remaining - loss / rate)
            removed[name] = removed.get(name, 0.0) + float(
                loss.sum() * self.pitch_nm**2
            )
        self.history.append({"operation": "etch", "removed_nm3": removed})
