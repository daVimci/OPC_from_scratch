"""Plotting helpers.

Changes from the original: every function builds its own ``Figure`` (the old
ones drew onto whatever global figure happened to be current, so consecutive
calls overlaid each other), uses ``origin="lower"`` so the y axis runs the
conventional way, labels axes in microns, and returns the figure instead of
calling ``show()``.  Saving is the caller's decision.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .imaging import screen_coordinates
from .optics import MaskPlane

__all__ = [
    "draw_mask",
    "draw_aerial_image",
    "draw_diffraction_pattern",
    "draw_opc_summary",
    "draw_error_history",
]

_UM = 1e6  # metres -> microns


def _extent_um(plane: MaskPlane):
    return tuple(v * _UM for v in plane.extent)


def _zoom(ax, plane: MaskPlane, zoom: float):
    """Restrict the view to a central fraction of the window."""
    if zoom >= 1.0:
        return
    ax.set_xlim(-plane.Lx * zoom / 2 * _UM, plane.Lx * zoom / 2 * _UM)
    ax.set_ylim(-plane.Ly * zoom / 2 * _UM, plane.Ly * zoom / 2 * _UM)


def draw_mask(mask: np.ndarray, plane: MaskPlane, *, title="Mask", zoom=1.0, ax=None):
    """Binary mask transmission."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(
        mask,
        extent=_extent_um(plane),
        origin="lower",
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    ax.set_title(title)
    _zoom(ax, plane, zoom)
    return ax.figure


def draw_aerial_image(
    intensity: np.ndarray,
    plane: MaskPlane,
    *,
    threshold: float | None = None,
    target: np.ndarray | None = None,
    title="Aerial image",
    zoom=1.0,
    ax=None,
):
    """Aerial image, optionally with the printed contour and target outline."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5))
    extent = _extent_um(plane)
    im = ax.imshow(
        intensity,
        extent=extent,
        origin="lower",
        cmap="inferno",
        interpolation="bilinear",
    )
    ax.figure.colorbar(im, ax=ax, label="I / I$_{clear}$", fraction=0.046)

    if threshold is not None:
        ax.contour(
            intensity,
            levels=[threshold],
            extent=extent,
            origin="lower",
            colors="cyan",
            linewidths=1.2,
        )
    if target is not None:
        ax.contour(
            target.astype(float),
            levels=[0.5],
            extent=extent,
            origin="lower",
            colors="lime",
            linewidths=0.9,
            linestyles="--",
        )

    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    ax.set_title(title)
    _zoom(ax, plane, zoom)
    return ax.figure


def draw_diffraction_pattern(
    field: np.ndarray,
    plane: MaskPlane,
    wavelength: float,
    z: float,
    *,
    zoom: float = 1.0,
    log_scale: bool = True,
    ax=None,
):
    """Free-space diffraction pattern produced by ``fresnel_propagate``."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5))

    u, v = screen_coordinates(plane, wavelength, z)
    du, dv = u[1] - u[0], v[1] - v[0]
    extent = [
        (u[0] - du / 2) * 1e3,
        (u[-1] + du / 2) * 1e3,
        (v[0] - dv / 2) * 1e3,
        (v[-1] + dv / 2) * 1e3,
    ]  # millimetres

    intensity = np.abs(field) ** 2
    shown = np.log10(intensity + intensity.max() * 1e-6) if log_scale else intensity

    im = ax.imshow(
        shown, extent=extent, origin="lower", cmap="inferno", interpolation="bilinear"
    )
    label = "log$_{10}$ intensity" if log_scale else "intensity"
    ax.figure.colorbar(im, ax=ax, label=label, fraction=0.046)

    if zoom < 1.0:
        ax.set_xlim(u[0] * zoom * 1e3, u[-1] * zoom * 1e3)
        ax.set_ylim(v[0] * zoom * 1e3, v[-1] * zoom * 1e3)

    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(f"Fresnel pattern at z = {z:g} m")
    return ax.figure


def draw_opc_summary(result, plane: MaskPlane, system, threshold: float, zoom=1.0):
    """Two-by-three before/after comparison of an OPC run."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))

    nominal_aerial = system.aerial_image(result.target)
    nominal_printed = nominal_aerial >= threshold

    draw_mask(
        result.target, plane, title="Target = nominal mask", zoom=zoom,
        ax=axes[0, 0],
    )
    draw_aerial_image(
        nominal_aerial,
        plane,
        threshold=threshold,
        target=result.target,
        title="Aerial image, no OPC",
        zoom=zoom,
        ax=axes[0, 1],
    )
    draw_mask(
        nominal_printed,
        plane,
        title=f"Printed, no OPC ({result.initial_error} px error)",
        zoom=zoom,
        ax=axes[0, 2],
    )

    draw_mask(result.mask, plane, title="OPC-corrected mask", zoom=zoom, ax=axes[1, 0])
    draw_aerial_image(
        result.aerial,
        plane,
        threshold=threshold,
        target=result.target,
        title="Aerial image, with OPC",
        zoom=zoom,
        ax=axes[1, 1],
    )
    draw_mask(
        result.printed,
        plane,
        title=f"Printed, with OPC ({result.final_error} px error)",
        zoom=zoom,
        ax=axes[1, 2],
    )

    fig.suptitle(
        f"Pixel OPC: error {result.initial_error} -> {result.final_error} "
        f"({result.improvement:.0%} better)  |  dashed green = target, "
        f"cyan = printed contour"
    )
    fig.tight_layout()
    return fig


def draw_error_history(result, ax=None):
    """Convergence of the mis-printed pixel count."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.plot(result.error_history, marker="o", ms=3)
    ax.axvline(result.best_iteration, color="tab:red", ls="--", lw=1, label="best")
    ax.set_xlabel("iteration")
    ax.set_ylabel("mis-printed pixels")
    ax.set_title("OPC convergence")
    ax.grid(alpha=0.3)
    ax.legend()
    return ax.figure


def draw_method_comparison(rows, plane, threshold, pixel_result, edge_result):
    """Three-by-three comparison of pixel-flipping and edge-fragment OPC.

    ``rows`` is the list of scored methods from ``compare.py`` in the order
    (no OPC, pixel, edge).
    """
    nominal, pixel, edge = rows
    fig, axes = plt.subplots(3, 3, figsize=(15, 14))

    # Row 1: the masks.
    draw_mask(nominal["mask"], plane, title="Target = nominal mask", ax=axes[0, 0])
    draw_mask(
        pixel["mask"],
        plane,
        title=f"Pixel-OPC mask (perimeter {pixel['perimeter']} px)",
        ax=axes[0, 1],
    )
    draw_mask(
        edge["mask"],
        plane,
        title=f"Edge-OPC mask (perimeter {edge['perimeter']} px)",
        ax=axes[0, 2],
    )

    # Row 2: what each mask actually prints.
    for ax, row in zip(axes[1], rows, strict=True):
        draw_mask(
            row["printed"],
            plane,
            title=(
                f"Printed, {row['name']}\n"
                f"{row['pixel_error']} px error, "
                f"RMS EPE {row['rms_epe']:.2f} nm"
            ),
            ax=ax,
        )
        ax.contour(
            row["target"] if "target" in row else nominal["mask"].astype(float),
            levels=[0.5],
            extent=_extent_um(plane),
            origin="lower",
            colors="lime",
            linewidths=0.8,
            linestyles="--",
        )

    # Row 3: convergence and the EPE distribution.
    ax = axes[2, 0]
    ax.plot(pixel_result.error_history, marker="o", ms=3, label="pixel flipping")
    ax.plot(edge_result.error_history, marker="s", ms=3, label="edge fragments")
    ax.set_xlabel("iteration")
    ax.set_ylabel("mis-printed pixels")
    ax.set_title("Convergence: pixel error")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[2, 1]
    ax.plot(
        edge_result.epe_history,
        marker="s",
        ms=3,
        color="tab:orange",
        label="edge fragments",
    )
    scale = plane.dx * 1e9 / np.sqrt(12)
    ax.axhline(
        scale,
        color="tab:red",
        ls="--",
        lw=1,
        label=f"grid quantisation scale ({scale:.2f} nm)",
    )
    ax.set_xlabel("iteration")
    ax.set_ylabel("RMS EPE (nm)")
    ax.set_title("Convergence: RMS EPE\n(pixel method does not optimise this)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2, 2]
    bins = np.linspace(
        min(r["epe"].min() for r in rows),
        max(r["epe"].max() for r in rows),
        30,
    )
    for row, colour in zip(
        rows, ("tab:gray", "tab:blue", "tab:orange"), strict=True
    ):
        ax.hist(
            row["epe"],
            bins=bins,
            alpha=0.55,
            color=colour,
            label=f"{row['name']} (RMS {row['rms_epe']:.2f} nm)",
        )
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("edge placement error (nm)")
    ax.set_ylabel("fragments")
    ax.set_title("EPE distribution at control points")
    ax.legend(fontsize=8)

    fig.suptitle(
        "Pixel flipping vs edge fragments, same target and same optics",
        fontsize=13,
    )
    fig.tight_layout()
    return fig


def draw_fragment_sweep(sweep, interaction_nm, nominal_rms, ax=None):
    """RMS and max EPE against fragment length.

    Both ends of the range fail, for opposite reasons: fragments longer than
    the optical interaction distance cannot deform an edge at all, while
    fragments much shorter than it compete for the same photons and oscillate.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))

    lengths = [r["length"] for r in sweep]
    ax.plot([r["rms"] for r in sweep], marker="o", label="RMS EPE")
    ax.plot([r["max"] for r in sweep], marker="s", label="max |EPE|")
    ax.set_xticks(range(len(lengths)))
    ax.set_xticklabels(lengths)
    ax.axhline(
        nominal_rms, color="tab:gray", ls=":", lw=1.2, label="no OPC (RMS)"
    )

    # Mark where fragments reach the optical interaction distance.
    for i, length in enumerate(lengths):
        if length >= interaction_nm:
            ax.axvline(
                i, color="tab:red", ls="--", lw=1,
                label=f"lambda/NA = {interaction_nm:.0f} nm",
            )
            break

    ax.set_xlabel("fragment length (nm)")
    ax.set_ylabel("edge placement error (nm)")
    ax.set_title("Choosing fragment length")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.figure.tight_layout()
    return ax.figure
