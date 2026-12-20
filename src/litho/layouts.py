"""Reference layouts used by the demos and tests.

Kept in the package rather than in a script so that the demo, the method
comparison and the test suite all correct the same geometry.
"""

from __future__ import annotations

from .optics import MaskPlane

__all__ = ["build_target", "NM", "UM"]

NM = 1e-9
UM = 1e-6


def build_target(plane: MaskPlane) -> MaskPlane:
    """A layout with the features OPC is supposed to fix.

    Corners, line ends and an isolated contact all distort differently, which
    makes the correction visible.
    """
    # L-shaped feature: inner and outer corners round off.
    plane.rectangle(x0=-0.40 * UM, y0=0.62 * UM, lx=1.20 * UM, ly=0.16 * UM)
    plane.rectangle(x0=0.12 * UM, y0=0.20 * UM, lx=0.16 * UM, ly=1.00 * UM)

    # Dense line pair: the line ends pull back.
    plane.rectangle(x0=-0.72 * UM, y0=-0.55 * UM, lx=0.14 * UM, ly=0.95 * UM)
    plane.rectangle(x0=-0.42 * UM, y0=-0.55 * UM, lx=0.14 * UM, ly=0.95 * UM)

    # Isolated contact: prints small and rounded.
    plane.rectangle(x0=0.75 * UM, y0=-0.70 * UM, lx=0.24 * UM, ly=0.24 * UM)
    return plane
