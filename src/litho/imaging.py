"""Forward optical models (replaces the propagation half of ``operate.py``).

Two distinct physical situations are provided, because the original code mixed
them together:

``ImagingSystem``
    A 4f projection system: mask -> lens pupil (low-pass) -> wafer.  This is
    what an aerial image and OPC are about.  There are **no** Fresnel chirp
    factors here; the pupil plane is the exact Fourier plane.

``fresnel_propagate``
    Free-space propagation over a distance z, for plain diffraction patterns.
    This is where the quadratic chirps belong.
"""

from __future__ import annotations

import warnings

import numpy as np

from .optics import MaskPlane, Pupil

__all__ = ["ImagingSystem", "fresnel_propagate", "screen_coordinates"]


class ImagingSystem:
    """Scalar, partially coherent imaging using the Abbe (source-sum) method.

    The image intensity is the incoherent sum over illumination directions::

        I(r) = sum_s w_s * | IFFT( FFT(t) * P(f + f_s) ) |^2

    Normalisation is physical rather than arbitrary: a fully clear mask gives
    ``I == 1`` everywhere, so a threshold such as 0.3 means "30% of clear-field
    dose".  The original ``Int / Int.sum()`` normalisation made the threshold
    depend on the grid size, which is why it could not be calibrated.

    Parameters
    ----------
    pupil : Pupil
    sigma : float
        Partial-coherence factor (source radius / pupil radius).  ``0`` gives
        fully coherent illumination.  Typical values are 0.3 - 0.9.
    n_source : int
        Side length of the Cartesian grid used to sample the circular source.
        Points outside the disc are dropped, so the actual count is smaller.
    """

    def __init__(self, pupil: Pupil, sigma: float = 0.0, n_source: int = 7):
        if sigma < 0:
            raise ValueError("sigma must be >= 0")

        self.pupil = pupil
        self.plane: MaskPlane = pupil.plane
        self.sigma = float(sigma)
        self.source_points, self.source_weights = self._build_source(n_source)

        # Pre-compute one shifted pupil per source point.  For the grids used
        # here this costs a few MB and saves recomputing it every OPC step.
        self._pupils = [
            pupil.evaluate(pupil.fxx + fsx, pupil.fyy + fsy)
            for fsx, fsy in self.source_points
        ]

    # ------------------------------------------------------------------
    def _build_source(self, n_source: int):
        """Sample a circular (conventional) source of radius sigma*NA/lambda."""
        if self.sigma == 0.0 or n_source <= 1:
            return np.zeros((1, 2)), np.ones(1)

        r_max = self.sigma * self.pupil.f_cutoff
        g = np.linspace(-r_max, r_max, n_source)
        gx, gy = np.meshgrid(g, g, indexing="xy")
        inside = gx**2 + gy**2 <= r_max**2
        points = np.column_stack([gx[inside], gy[inside]])
        weights = np.full(len(points), 1.0 / len(points))
        return points, weights

    @property
    def n_source_points(self) -> int:
        return len(self.source_points)

    # ------------------------------------------------------------------
    def aerial_image(self, mask: np.ndarray) -> np.ndarray:
        """Intensity at the wafer, normalised so clear field == 1."""
        mask = np.asarray(mask, dtype=float)
        if mask.shape != (self.plane.Ny, self.plane.Nx):
            raise ValueError(
                f"mask shape {mask.shape} does not match plane "
                f"{(self.plane.Ny, self.plane.Nx)}"
            )

        spectrum = np.fft.fft2(mask)
        intensity = np.zeros_like(mask)
        for P, w in zip(self._pupils, self.source_weights, strict=True):
            field = np.fft.ifft2(spectrum * P)
            intensity += w * (field.real**2 + field.imag**2)
        return intensity

    def resist_image(self, mask: np.ndarray, threshold: float = 0.3) -> np.ndarray:
        """Constant-threshold resist model -> binary printed pattern."""
        return self.aerial_image(mask) >= threshold

    def __repr__(self) -> str:
        return (
            f"ImagingSystem({self.pupil!r}, sigma={self.sigma}, "
            f"{self.n_source_points} source points)"
        )


# ----------------------------------------------------------------------
# Free-space diffraction (kept from the original ``fft_diff_pattern``)
# ----------------------------------------------------------------------
def fresnel_propagate(
    field: np.ndarray,
    plane: MaskPlane,
    wavelength: float,
    z: float,
) -> np.ndarray:
    """Single-FFT Fresnel propagation of ``field`` over a distance ``z``.

    Returns the complex field on the observation plane, with the DC component
    centred (``fftshift`` applied) so it is ready for plotting.  The observation
    grid spacing is ``wavelength * z / Lx`` -- see :func:`screen_coordinates`.

    The Fresnel number ``Lx * Ly / (wavelength * z)`` should not be very large,
    otherwise the quadratic phase is under-sampled and the result is aliased.
    """
    u, _ = screen_coordinates(plane, wavelength, z)
    max_angle = np.degrees(np.arctan(abs(u[-1]) / z))
    if max_angle > 20.0:
        warnings.warn(
            f"observation window subtends {max_angle:.0f} deg; the paraxial "
            "Fresnel approximation is not valid here. Use a larger aperture, "
            "a shorter distance, or a longer wavelength.",
            RuntimeWarning,
            stacklevel=2,
        )

    k = 2 * np.pi / wavelength
    chirp_in = np.exp(1j * k / (2 * z) * (plane.xx**2 + plane.yy**2))
    spectrum = np.fft.fft2(field * chirp_in)

    _, v = screen_coordinates(plane, wavelength, z)
    uu, vv = np.meshgrid(u, v, indexing="xy")
    prefactor = (
        np.exp(1j * k * z)
        / (1j * wavelength * z)
        * np.exp(1j * k / (2 * z) * (uu**2 + vv**2))
        * (plane.dx * plane.dy)
    )
    return prefactor * np.fft.fftshift(spectrum)


def screen_coordinates(plane: MaskPlane, wavelength: float, z: float):
    """Observation-plane coordinates matching :func:`fresnel_propagate`."""
    du = wavelength * z / plane.Lx
    dv = wavelength * z / plane.Ly
    u = du * (np.arange(plane.Nx) - plane.Nx // 2)
    v = dv * (np.arange(plane.Ny) - plane.Ny // 2)
    return u, v
