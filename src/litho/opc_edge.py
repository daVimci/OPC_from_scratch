"""Edge-fragment OPC: the approach production OPC tools actually use.

Instead of nudging individual pixels, the target polygon edges are cut into
fragments, each fragment gets one scalar bias, and that bias is driven by the
edge placement error (EPE) measured at the fragment's control point:

    bias_i  <-  bias_i - gain * EPE_i

The mask is then rebuilt by displacing every edge along its outward normal by
its fragment's bias.  Because a fragment moves as a rigid unit, the result stays
a clean Manhattan polygon that a mask writer can actually make -- which is the
main thing pixel flipping cannot guarantee.

Geometry assumption
-------------------
Edges are horizontal or vertical (Manhattan layout).  Real layout data is
Manhattan, so this is not much of a restriction, but a 45-degree layout would
need the normals generalised.

Rasterisation
-------------
Displacing an edge is done with a signed distance field rather than by editing
polygon coordinates: ``mask = sdf <= bias``.  This keeps everything on the same
grid as the imaging model.  The cost is that bias is quantised to about one
pixel, which is the direct analogue of snapping to the mask manufacturing grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import (
    distance_transform_cdt,
    distance_transform_edt,
    map_coordinates,
)

from .imaging import ImagingSystem
from .metrics import pattern_error

__all__ = ["Fragment", "EdgeOPCResult", "fragment_edges", "run_edge_opc"]


@dataclass
class Fragment:
    """One piece of a target edge, moved as a rigid unit."""

    pixels: np.ndarray  # (k, 2) array of (row, col) along the edge
    normal: tuple[int, int]  # outward (dy, dx), one of the four axes
    control: tuple[int, int]  # (row, col) where EPE is measured
    bias: float = 0.0  # displacement along the normal, in pixels


@dataclass
class EdgeOPCResult:
    """Outcome of an edge-fragment OPC run.

    Warning
    -------
    The EPE figures are measured at *this run's own* control points, so they
    are only comparable within one fragmentation.  Coarse fragments place their
    control points at the midpoints of long straight edges, where EPE is
    naturally small, and so flatter themselves: on the same uncorrected mask,
    2000 nm fragments report 1.6 nm RMS where 90 nm fragments report 8.0 nm.
    To compare fragment lengths, score every run against one fixed external
    gauge, as ``compare.py`` does.
    """

    mask: np.ndarray
    target: np.ndarray
    aerial: np.ndarray
    printed: np.ndarray
    fragments: list[Fragment]
    error_history: list[int] = field(default_factory=list)
    epe_history: list[float] = field(default_factory=list)
    max_epe_history: list[float] = field(default_factory=list)
    best_iteration: int = 0

    @property
    def initial_error(self) -> int:
        return self.error_history[0] if self.error_history else 0

    @property
    def final_error(self) -> int:
        return min(self.error_history) if self.error_history else 0

    @property
    def improvement(self) -> float:
        if not self.error_history or self.initial_error == 0:
            return 0.0
        return 1.0 - self.final_error / self.initial_error

    @property
    def initial_rms_epe(self) -> float:
        return self.epe_history[0] if self.epe_history else 0.0

    @property
    def final_rms_epe(self) -> float:
        return min(self.epe_history) if self.epe_history else 0.0


# ----------------------------------------------------------------------
# fragmentation
# ----------------------------------------------------------------------
def _runs(indices: np.ndarray) -> list[np.ndarray]:
    """Split a sorted index array into contiguous runs."""
    if len(indices) == 0:
        return []
    breaks = np.nonzero(np.diff(indices) != 1)[0] + 1
    return np.split(indices, breaks)


def fragment_edges(target: np.ndarray, fragment_px: int) -> list[Fragment]:
    """Cut the target boundary into fragments of at most ``fragment_px`` pixels.

    Fragment length is the key knob in real OPC: short fragments give more
    correction freedom but a more complex, more expensive mask, and eventually
    they start fighting each other because neighbouring control points are
    within one optical interaction radius.
    """
    target = np.asarray(target) > 0.5
    ny, nx = target.shape
    fragments: list[Fragment] = []

    # Outward normal (dy, dx) paired with the neighbour that must be dark.
    directions = {
        (0, 1): np.pad(~target[:, 1:], ((0, 0), (0, 1)), constant_values=True),
        (0, -1): np.pad(~target[:, :-1], ((0, 0), (1, 0)), constant_values=True),
        (1, 0): np.pad(~target[1:, :], ((0, 1), (0, 0)), constant_values=True),
        (-1, 0): np.pad(~target[:-1, :], ((1, 0), (0, 0)), constant_values=True),
    }

    for normal, outside in directions.items():
        edge = target & outside
        vertical = normal[1] != 0  # edge runs along rows

        # Walk each line the edge can lie on and split it into runs, so that
        # fragments follow the contour instead of jumping between features.
        n_lines = nx if vertical else ny
        for line in range(n_lines):
            column = edge[:, line] if vertical else edge[line, :]
            positions = np.nonzero(column)[0]

            for run in _runs(positions):
                n_frag = max(int(np.ceil(len(run) / fragment_px)), 1)
                for piece in np.array_split(run, n_frag):
                    if len(piece) == 0:
                        continue
                    if vertical:
                        pixels = np.column_stack(
                            [piece, np.full(len(piece), line)]
                        )
                    else:
                        pixels = np.column_stack(
                            [np.full(len(piece), line), piece]
                        )
                    mid = pixels[len(pixels) // 2]
                    fragments.append(
                        Fragment(
                            pixels=pixels,
                            normal=normal,
                            control=(int(mid[0]), int(mid[1])),
                        )
                    )

    return fragments


# ----------------------------------------------------------------------
# EPE measurement and mask reconstruction
# ----------------------------------------------------------------------
def measure_epe(
    aerial: np.ndarray,
    fragment: Fragment,
    threshold: float,
    search_px: float = 12.0,
    samples_per_px: int = 8,
) -> float:
    """Edge placement error at a control point, in pixels.

    Positive means the printed contour sits outside the target edge
    (over-printing); negative means pull-back.  Measured by sampling the aerial
    image along the outward normal and interpolating the threshold crossing
    nearest the nominal edge.

    The nominal edge lies half a pixel outside the control pixel, since the
    control pixel is the last one inside the target.
    """
    r0, c0 = fragment.control
    dy, dx = fragment.normal

    s = np.linspace(
        -search_px, search_px, int(2 * search_px * samples_per_px) + 1
    )
    values = map_coordinates(
        aerial, [r0 + dy * s, c0 + dx * s], order=1, mode="nearest"
    )

    signed = values - threshold
    crossings = np.nonzero(np.diff(np.signbit(signed)))[0]
    if len(crossings) == 0:
        # Never crosses: the whole neighbourhood is dark or fully exposed.
        return -search_px if values.max() < threshold else search_px

    edge_at = 0.5
    best, best_gap = edge_at, np.inf
    for i in crossings:
        a, b = signed[i], signed[i + 1]
        frac = 0.0 if a == b else a / (a - b)
        position = s[i] + frac * (s[i + 1] - s[i])
        gap = abs(position - edge_at)
        if gap < best_gap:
            best, best_gap = position, gap

    return float(best - edge_at)


def _signed_distance(target: np.ndarray) -> np.ndarray:
    """Signed distance in pixels: negative inside, positive outside.

    The chessboard (Chebyshev) metric is used rather than Euclidean.  With a
    Euclidean field, growing an edge by ``b`` pixels needs ``sqrt(2) * b`` at a
    convex corner, so the diagonal block never fills and a serif comes out
    notched -- a contact pad ends up looking like a flower.  Chessboard distance
    dilates by a square, which is what displacing two perpendicular polygon
    edges sharing a vertex actually does.
    """
    target = np.asarray(target) > 0.5
    outside = distance_transform_cdt(~target, metric="chessboard")
    inside = distance_transform_cdt(target, metric="chessboard")
    return outside.astype(float) - inside.astype(float)


def _fragment_ownership(target: np.ndarray, fragments: list[Fragment]):
    """Map every pixel to the fragment whose edge is nearest to it."""
    owner = np.full(target.shape, -1, dtype=int)
    for k, frag in enumerate(fragments):
        owner[frag.pixels[:, 0], frag.pixels[:, 1]] = k

    _, (iy, ix) = distance_transform_edt(owner < 0, return_indices=True)
    return owner[iy, ix]


def build_biased_mask(
    sdf: np.ndarray, ownership: np.ndarray, biases: np.ndarray
) -> np.ndarray:
    """Displace each edge outward by its fragment's bias."""
    return sdf <= biases[ownership] + 0.5


# ----------------------------------------------------------------------
# main loop
# ----------------------------------------------------------------------
def run_edge_opc(
    system: ImagingSystem,
    target: np.ndarray,
    *,
    threshold: float = 0.3,
    iterations: int = 20,
    fragment_nm: float = 90.0,
    gain: float = 0.35,
    max_bias_nm: float = 120.0,
    verbose: bool = False,
) -> EdgeOPCResult:
    """Correct ``target`` by biasing edge fragments against measured EPE.

    Parameters
    ----------
    fragment_nm : float
        Target fragment length.  Below roughly ``lambda / (4 NA)`` neighbouring
        fragments start competing for the same photons and the loop gets noisy.
    gain : float
        Fraction of the measured EPE applied as a correction each iteration.
        Values near 1 overshoot because moving one edge changes its neighbours;
        0.4 - 0.7 is the usual range.
    max_bias_nm : float
        Clamp on how far an edge may move, standing in for a mask rule check.
    """
    target = np.asarray(target) > 0.5
    plane = system.plane
    if target.shape != (plane.Ny, plane.Nx):
        raise ValueError("target shape does not match the imaging grid")

    pixel_nm = plane.dx * 1e9
    fragment_px = max(int(round(fragment_nm / pixel_nm)), 1)
    max_bias_px = max_bias_nm / pixel_nm

    fragments = fragment_edges(target, fragment_px)
    if not fragments:
        raise ValueError("target has no edges to correct")

    sdf = _signed_distance(target)
    ownership = _fragment_ownership(target, fragments)
    biases = np.zeros(len(fragments))

    mask = target.copy()
    aerial = system.aerial_image(mask)
    printed = aerial >= threshold

    def epe_stats(image):
        values = np.array(
            [measure_epe(image, f, threshold) for f in fragments]
        )
        return values, float(np.sqrt(np.mean(values**2)) * pixel_nm), float(
            np.abs(values).max() * pixel_nm
        )

    epe, rms, worst = epe_stats(aerial)
    best_error = pattern_error(printed, target)

    history = [best_error]
    epe_history = [rms]
    max_epe_history = [worst]
    best = {"mask": mask.copy(), "aerial": aerial, "printed": printed, "iter": 0}
    best_rms = rms

    if verbose:
        print(
            f"iter  0: {best_error:5d} px error, RMS EPE {rms:6.2f} nm, "
            f"max {worst:6.2f} nm  ({len(fragments)} fragments)"
        )

    for it in range(1, iterations + 1):
        biases = np.clip(biases - gain * epe, -max_bias_px, max_bias_px)
        mask = build_biased_mask(sdf, ownership, biases)

        aerial = system.aerial_image(mask)
        printed = aerial >= threshold
        epe, rms, worst = epe_stats(aerial)
        err = pattern_error(printed, target)

        history.append(err)
        epe_history.append(rms)
        max_epe_history.append(worst)

        # RMS EPE is the quantity being optimised, so it selects the best mask.
        if rms < best_rms:
            best_rms = rms
            best = {
                "mask": mask.copy(),
                "aerial": aerial,
                "printed": printed,
                "iter": it,
            }

        if verbose:
            flag = " *" if rms == best_rms else ""
            print(
                f"iter {it:2d}: {err:5d} px error, RMS EPE {rms:6.2f} nm, "
                f"max {worst:6.2f} nm{flag}"
            )

    for frag, bias in zip(fragments, biases, strict=True):
        frag.bias = float(bias)

    return EdgeOPCResult(
        mask=best["mask"],
        target=target,
        aerial=best["aerial"],
        printed=best["printed"],
        fragments=fragments,
        error_history=history,
        epe_history=epe_history,
        max_epe_history=max_epe_history,
        best_iteration=best["iter"],
    )
