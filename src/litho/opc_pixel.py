"""Iterative pixel-based optical proximity correction.

The original ``operate.opc`` had three problems that made it a no-op:

1. It only ever *added* material (``update_num_neighbors`` writes 1s), so it
   could never fix over-printing, and the mask grew without bound.
2. It compared the aerial image against a fixed 1e-5 cut-off instead of against
   the *target* pattern, so it had no notion of what "correct" means.
3. It returned ``variance_imag`` -- an intensity map -- rather than a mask, so
   the corrected mask was thrown away.

The scheme here is the standard pixel-flipping loop: simulate, compare the
printed contour to the target, blur the error to spread the correction over a
neighbourhood, and nudge a grey-level mask that is re-binarised each step.
Corner serifs and line-end hammerheads emerge on their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

from .imaging import ImagingSystem
from .metrics import pattern_error

__all__ = ["PixelOPCResult", "run_pixel_opc"]

# Width of the sigmoid resist used as the error signal, in units of clear-field
# intensity.  Small values approach a hard threshold but make the loop stiff.
_SIGMOID_WIDTH = 0.04

# Per-iteration step decay.
_DECAY = 0.93


@dataclass
class PixelOPCResult:
    """Outcome of an OPC run."""

    mask: np.ndarray  # best binary mask found
    target: np.ndarray  # binary target pattern
    aerial: np.ndarray  # aerial image of ``mask``
    printed: np.ndarray  # binary resist image of ``mask``
    error_history: list[int] = field(default_factory=list)
    best_iteration: int = 0

    @property
    def initial_error(self) -> int:
        return self.error_history[0] if self.error_history else 0

    @property
    def final_error(self) -> int:
        return min(self.error_history) if self.error_history else 0

    @property
    def improvement(self) -> float:
        """Fractional reduction in mis-printed pixels."""
        if not self.error_history or self.initial_error == 0:
            return 0.0
        return 1.0 - self.final_error / self.initial_error


def run_pixel_opc(
    system: ImagingSystem,
    target: np.ndarray,
    *,
    threshold: float = 0.3,
    iterations: int = 30,
    step: float = 0.15,
    blur_nm: float = 40.0,
    max_bias_nm: float = 120.0,
    verbose: bool = False,
) -> PixelOPCResult:
    """Correct ``target`` so that it prints as closely as possible to itself.

    Parameters
    ----------
    system : ImagingSystem
        Forward model; must share the grid the target is defined on.
    target : array of bool or 0/1
        Desired printed pattern (also used as the starting mask).
    threshold : float
        Constant-threshold resist level, in units of clear-field intensity.
    iterations : int
        Maximum number of correction steps.
    step : float
        Grey-level update per iteration.  Larger converges faster but can
        oscillate; 0.1 - 0.4 is a sensible range.
    blur_nm : float
        Std-dev of the Gaussian used to spread the error signal.  Roughly the
        optical interaction range; ~ lambda / (2 NA) is a good starting point.
    max_bias_nm : float
        Hard limit on how far the mask may grow outside the target, standing in
        for a mask-rule check.  Prevents runaway serifs.
    verbose : bool
        Print the pixel error at each iteration.
    """
    target = np.asarray(target) > 0.5
    plane = system.plane
    if target.shape != (plane.Ny, plane.Nx):
        raise ValueError("target shape does not match the imaging grid")

    pixel_nm = min(plane.dx, plane.dy) * 1e9
    blur_px = max(blur_nm / pixel_nm, 0.5)
    bias_px = max(int(round(max_bias_nm / pixel_nm)), 1)

    # Region the mask is allowed to occupy: target grown by the bias limit.
    allowed = binary_dilation(target, iterations=bias_px)

    grey = target.astype(float)
    mask = target.copy()

    aerial = system.aerial_image(mask)
    printed = aerial >= threshold
    best_error = pattern_error(printed, target)

    history = [best_error]
    best = {"mask": mask.copy(), "aerial": aerial, "printed": printed, "iter": 0}
    reference: float | None = None

    if verbose:
        print(f"iter  0: {best_error:6d} mis-printed pixels (uncorrected)")

    for it in range(1, iterations + 1):
        # Smooth stand-in for the resist.  A hard (printed != target) signal is
        # discontinuous and makes the loop oscillate; the sigmoid also fades out
        # where the image already clears threshold comfortably, so well-formed
        # regions stop being nudged.
        resist = 1.0 / (1.0 + np.exp(-(aerial - threshold) / _SIGMOID_WIDTH))
        error = target.astype(float) - resist

        correction = gaussian_filter(error, sigma=blur_px, mode="nearest")
        peak = np.abs(correction).max()
        if peak < 1e-6:
            break

        # Scale against the *first* iteration's peak, not the current one.
        # Renormalising every step would hold the update at full strength no
        # matter how small the remaining error is, so the loop could never
        # settle.  With a fixed reference the update shrinks as the error does.
        if reference is None:
            reference = peak

        grey = np.clip(grey + step * _DECAY**it * correction / reference, 0.0, 1.0)
        grey[~allowed] = 0.0

        mask = grey >= 0.5
        aerial = system.aerial_image(mask)
        printed = aerial >= threshold
        err = pattern_error(printed, target)
        history.append(err)

        if err < best_error:
            best_error = err
            best = {
                "mask": mask.copy(),
                "aerial": aerial,
                "printed": printed,
                "iter": it,
            }

        if verbose:
            flag = " *" if err == best_error else ""
            print(f"iter {it:2d}: {err:6d} mis-printed pixels{flag}")

    return PixelOPCResult(
        mask=best["mask"],
        target=target,
        aerial=best["aerial"],
        printed=best["printed"],
        error_history=history,
        best_iteration=best["iter"],
    )
