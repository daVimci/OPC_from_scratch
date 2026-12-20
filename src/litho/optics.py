"""Grids, masks and pupils for a scalar projection-lithography model.

Conventions used throughout the package
---------------------------------------
* ``Lx``/``Ly`` are the **full** width/height of the simulation window (metres),
  so the grid spans ``[-Lx/2, +Lx/2)``.
* Arrays are indexed ``[row, col] == [y, x]``.
* Row 0 corresponds to ``y[0] = -Ly/2``, so plots must use ``origin="lower"``.
* Spatial frequencies follow ``numpy.fft.fftfreq`` ordering (DC at index 0,
  *not* centred).  Nothing in this package uses ``fftshift`` for computation --
  shifting is only ever done for display.  This removes a whole class of
  "why is my image translated by N/2?" bugs.
"""

from __future__ import annotations

import numpy as np

__all__ = ["MaskPlane", "Pupil"]


class MaskPlane:
    """Sampled object plane holding a binary amplitude transmission mask.

    Parameters
    ----------
    Lx, Ly : float
        Full extent of the window in metres.
    Nx, Ny : int
        Number of samples along x and y.
    """

    def __init__(self, Lx: float, Ly: float, Nx: int, Ny: int):
        if Nx <= 0 or Ny <= 0:
            raise ValueError("Nx and Ny must be positive")
        if Lx <= 0 or Ly <= 0:
            raise ValueError("Lx and Ly must be positive")

        self.Lx, self.Ly = float(Lx), float(Ly)
        self.Nx, self.Ny = int(Nx), int(Ny)

        self.dx = self.Lx / self.Nx
        self.dy = self.Ly / self.Ny

        self.x = (np.arange(self.Nx) - self.Nx // 2) * self.dx
        self.y = (np.arange(self.Ny) - self.Ny // 2) * self.dy
        self.xx, self.yy = np.meshgrid(self.x, self.y, indexing="xy")

        # Amplitude transmission, 0 (opaque) .. 1 (clear).
        self.t = np.zeros((self.Ny, self.Nx), dtype=float)

    # ------------------------------------------------------------------
    # geometry primitives -- all use max() so overlapping shapes stay binary
    # ------------------------------------------------------------------
    def rectangle(self, x0: float, y0: float, lx: float, ly: float) -> MaskPlane:
        """Add a clear rectangle centred on (x0, y0) with size lx by ly."""
        inside = (np.abs(self.xx - x0) <= lx / 2) & (np.abs(self.yy - y0) <= ly / 2)
        self.t = np.maximum(self.t, inside.astype(float))
        return self

    def circle(self, x0: float, y0: float, radius: float) -> MaskPlane:
        """Add a clear disc centred on (x0, y0)."""
        inside = (self.xx - x0) ** 2 + (self.yy - y0) ** 2 <= radius**2
        self.t = np.maximum(self.t, inside.astype(float))
        return self

    def from_array(self, array: np.ndarray) -> MaskPlane:
        """Replace the transmission with ``array`` (shape must match)."""
        array = np.asarray(array, dtype=float)
        if array.shape != self.t.shape:
            raise ValueError(f"expected shape {self.t.shape}, got {array.shape}")
        self.t = array
        return self

    def clear(self) -> MaskPlane:
        self.t = np.zeros_like(self.t)
        return self

    # ------------------------------------------------------------------
    @property
    def extent(self) -> tuple[float, float, float, float]:
        """``(left, right, bottom, top)`` for ``imshow(origin="lower")``."""
        return (
            self.x[0] - self.dx / 2,
            self.x[-1] + self.dx / 2,
            self.y[0] - self.dy / 2,
            self.y[-1] + self.dy / 2,
        )

    def __repr__(self) -> str:
        return (
            f"MaskPlane({self.Lx * 1e6:.3g}um x {self.Ly * 1e6:.3g}um, "
            f"{self.Nx}x{self.Ny}, dx={self.dx * 1e9:.3g}nm)"
        )


class Pupil:
    """Circular projection-lens pupil defined by numerical aperture.

    This is the *lens*, not a screen: it low-pass filters the mask spectrum at
    the cut-off frequency ``NA / wavelength``.  The original code used a
    rectangular aperture on a "screen", which is not what a projection lens
    does.

    Parameters
    ----------
    plane : MaskPlane
        Supplies the sampling grid.
    wavelength : float
        Vacuum wavelength in metres (e.g. 193e-9 for ArF).
    NA : float
        Numerical aperture on the image side.
    defocus : float
        Defocus in metres; introduces the exact (non-paraxial) defocus phase.
    n : float
        Refractive index of the image-side medium (1.0 dry, 1.44 water).
    """

    def __init__(
        self,
        plane: MaskPlane,
        wavelength: float,
        NA: float,
        defocus: float = 0.0,
        n: float = 1.0,
    ):
        self.plane = plane
        self.wavelength = float(wavelength)
        self.NA = float(NA)
        self.defocus = float(defocus)
        self.n = float(n)

        if self.wavelength <= 0:
            raise ValueError("wavelength must be positive")
        if not 0 < self.NA <= self.n + 1e-12:
            raise ValueError(
                f"require 0 < NA <= n, got NA={self.NA} with n={self.n}. "
                "NA above 1 needs an immersion medium (n=1.44 for water)."
            )

        # fftfreq ordering -- matches fft2 output directly, no shifting needed.
        self.fx = np.fft.fftfreq(plane.Nx, d=plane.dx)
        self.fy = np.fft.fftfreq(plane.Ny, d=plane.dy)
        self.fxx, self.fyy = np.meshgrid(self.fx, self.fy, indexing="xy")

        self.f_cutoff = self.NA / self.wavelength
        self.check_sampling()

        self.P = self.evaluate(self.fxx, self.fyy)

    # ------------------------------------------------------------------
    def evaluate(self, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
        """Complex pupil sampled at arbitrary frequency coordinates.

        Used by the Abbe partial-coherence sum, which needs the pupil shifted
        by each source point.
        """
        f2 = fx**2 + fy**2
        inside = f2 <= self.f_cutoff**2
        P = inside.astype(complex)

        if self.defocus != 0.0:
            # exp(i k_z z) with k_z = 2*pi/lambda * sqrt(n^2 - (lambda f)^2)
            radicand = np.maximum(self.n**2 - (self.wavelength**2) * f2, 0.0)
            kz = 2 * np.pi / self.wavelength * np.sqrt(radicand)
            P = P * np.exp(1j * kz * self.defocus)

        return P

    def check_sampling(self) -> None:
        """Warn if the grid cannot represent frequencies up to the cut-off."""
        f_nyq = min(1 / (2 * self.plane.dx), 1 / (2 * self.plane.dy))
        if self.f_cutoff > f_nyq:
            raise ValueError(
                f"grid is too coarse: pupil cut-off {self.f_cutoff:.3e} 1/m "
                f"exceeds Nyquist {f_nyq:.3e} 1/m. Increase Nx/Ny."
            )

    @property
    def rayleigh_resolution(self) -> float:
        """Rayleigh half-pitch resolution, 0.5 * lambda / NA (metres)."""
        return 0.5 * self.wavelength / self.NA

    def __repr__(self) -> str:
        return (
            f"Pupil(lambda={self.wavelength * 1e9:.0f}nm, NA={self.NA}, "
            f"defocus={self.defocus * 1e9:.0f}nm, "
            f"R={self.rayleigh_resolution * 1e9:.1f}nm)"
        )
