"""Scalar projection-lithography imaging and optical proximity correction.

A small, dependency-light simulator for 193 nm projection lithography:
partially coherent aerial-image computation, free-space Fresnel diffraction,
and two OPC algorithms (pixel flipping and edge-fragment biasing) that can be
scored against each other on the same gauge.

    from litho import ImagingSystem, MaskPlane, Pupil, run_edge_opc, run_pixel_opc
"""

from __future__ import annotations

from .imaging import ImagingSystem, fresnel_propagate, screen_coordinates
from .layouts import build_target
from .metrics import mask_perimeter, pattern_error
from .opc_edge import EdgeOPCResult, Fragment, fragment_edges, measure_epe, run_edge_opc
from .opc_pixel import PixelOPCResult, run_pixel_opc
from .optics import MaskPlane, Pupil

__version__ = "0.1.0"

__all__ = [
    "EdgeOPCResult",
    "Fragment",
    "ImagingSystem",
    "MaskPlane",
    "PixelOPCResult",
    "Pupil",
    "build_target",
    "fragment_edges",
    "fresnel_propagate",
    "measure_epe",
    "mask_perimeter",
    "pattern_error",
    "run_edge_opc",
    "run_pixel_opc",
    "screen_coordinates",
]
