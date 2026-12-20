"""Regression tests.  Run with ``pytest -q``.

The original ``test.py`` was entirely commented out, so it asserted nothing.
These tests pin down the properties that actually matter: normalisation,
the diffraction limit, geometry handling, and that OPC improves the pattern.
"""

from __future__ import annotations

import numpy as np
import pytest

from litho.imaging import ImagingSystem, fresnel_propagate, screen_coordinates
from litho.metrics import pattern_error
from litho.opc_pixel import run_pixel_opc
from litho.optics import MaskPlane, Pupil

NM = 1e-9
UM = 1e-6


@pytest.fixture
def plane():
    return MaskPlane(2 * UM, 2 * UM, 128, 128)


@pytest.fixture
def system(plane):
    return ImagingSystem(Pupil(plane, 193 * NM, 0.9), sigma=0.5, n_source=5)


# ----------------------------------------------------------------------
# grid and geometry
# ----------------------------------------------------------------------
def test_grid_spans_full_extent(plane):
    assert plane.dx == pytest.approx(2 * UM / 128)
    assert plane.x[-1] - plane.x[0] == pytest.approx(2 * UM - plane.dx)


def test_overlapping_shapes_stay_binary(plane):
    """The original ``+=`` on np.select gave 2 where shapes overlapped."""
    plane.rectangle(0, 0, 1 * UM, 1 * UM)
    plane.rectangle(0.2 * UM, 0.2 * UM, 1 * UM, 1 * UM)
    plane.circle(0, 0, 0.3 * UM)
    assert set(np.unique(plane.t)) <= {0.0, 1.0}


def test_from_array_rejects_wrong_shape(plane):
    with pytest.raises(ValueError):
        plane.from_array(np.zeros((10, 10)))


def test_pupil_rejects_undersampled_grid():
    coarse = MaskPlane(4 * UM, 4 * UM, 16, 16)  # dx = 250 nm
    with pytest.raises(ValueError, match="too coarse"):
        Pupil(coarse, 193 * NM, 0.9)


# ----------------------------------------------------------------------
# imaging model
# ----------------------------------------------------------------------
def test_clear_field_is_unity(system, plane):
    """Normalisation must be physical so a threshold is meaningful."""
    intensity = system.aerial_image(np.ones((plane.Ny, plane.Nx)))
    assert np.allclose(intensity, 1.0, atol=1e-12)


def test_opaque_mask_is_dark(system, plane):
    intensity = system.aerial_image(np.zeros((plane.Ny, plane.Nx)))
    assert np.allclose(intensity, 0.0, atol=1e-12)


def test_intensity_is_real_and_non_negative(system, plane):
    plane.rectangle(0, 0, 0.4 * UM, 0.4 * UM)
    intensity = system.aerial_image(plane.t)
    assert intensity.dtype.kind == "f"
    assert intensity.min() >= 0.0


def test_image_is_not_shifted(system, plane):
    """fftshift bugs show up as a half-window translation.

    The centroid is used rather than argmax: inside a large feature the image
    is flat with ringing, so the brightest pixel is not the centre.
    """
    plane.rectangle(0, 0, 0.5 * UM, 0.5 * UM)
    intensity = system.aerial_image(plane.t)

    rows, cols = np.indices(intensity.shape)
    total = intensity.sum()
    cy = (intensity * rows).sum() / total
    cx = (intensity * cols).sum() / total

    assert abs(cy - plane.Ny // 2) < 1.0
    assert abs(cx - plane.Nx // 2) < 1.0


def test_pupil_blocks_sub_resolution_pitch():
    """Below the cut-off pitch lambda/NA the image must be flat."""
    p = MaskPlane(4 * UM, 4 * UM, 512, 512)
    sys_ = ImagingSystem(Pupil(p, 193 * NM, 0.9), sigma=0.0)

    def contrast(pitch_px):
        column = (np.arange(p.Nx) % pitch_px) < pitch_px // 2
        img = sys_.aerial_image(np.tile(column.astype(float), (p.Ny, 1)))
        return (img.max() - img.min()) / (img.max() + img.min())

    assert contrast(64) > 0.9  # 500 nm pitch, well resolved
    assert contrast(16) < 1e-6  # 125 nm pitch, below 214 nm cut-off


def test_larger_na_resolves_finer_pitch():
    # Nx must be divisible by the pitch: a grating that does not tile the
    # window exactly is discontinuous across the periodic FFT boundary, and
    # the resulting low-frequency leakage passes the pupil and fakes contrast.
    p = MaskPlane(4 * UM, 4 * UM, 480, 480)
    column = (np.arange(p.Nx) % 24) < 12  # 200 nm pitch
    grating = np.tile(column.astype(float), (p.Ny, 1))

    def contrast(na, medium=1.0):
        pupil = Pupil(p, 193 * NM, na, n=medium)
        img = ImagingSystem(pupil, sigma=0.0).aerial_image(grating)
        return (img.max() - img.min()) / (img.max() + img.min())

    assert contrast(0.85) < 1e-6  # dry, cut-off pitch 227 nm
    assert contrast(1.20, medium=1.44) > 0.5  # water immersion, 161 nm


def test_na_above_medium_index_is_rejected(plane):
    with pytest.raises(ValueError, match="immersion"):
        Pupil(plane, 193 * NM, 1.2, n=1.0)


def test_defocus_reduces_contrast(plane):
    plane.rectangle(0, 0, 0.3 * UM, 1.5 * UM)

    def contrast(defocus):
        pupil = Pupil(plane, 193 * NM, 0.9, defocus=defocus)
        img = ImagingSystem(pupil, sigma=0.5, n_source=5).aerial_image(plane.t)
        return img.max() - img.min()

    assert contrast(300 * NM) < contrast(0.0)


def test_aerial_image_rejects_mismatched_mask(system):
    with pytest.raises(ValueError, match="does not match"):
        system.aerial_image(np.ones((64, 64)))


# ----------------------------------------------------------------------
# free-space propagation
# ----------------------------------------------------------------------
def test_single_slit_matches_sinc():
    L, a, n = 4e-3, 200e-6, 2048
    lam, z = 532 * NM, 2.0
    p = MaskPlane(L, L, n, n)
    p.rectangle(0, 0, a, L)  # slit spanning the window vertically

    field = fresnel_propagate(p.t, p, lam, z)
    u, _ = screen_coordinates(p, lam, z)
    cut = np.abs(field[n // 2]) ** 2
    cut /= cut.max()

    analytic = np.sinc(a * u / (lam * z)) ** 2
    window = np.abs(u) < 6 * lam * z / a
    assert np.abs(cut[window] - analytic[window]).max() < 5e-3


def test_fresnel_warns_outside_paraxial_range():
    p = MaskPlane(3 * UM, 3 * UM, 64, 64)
    p.rectangle(0, 0, 1 * UM, 1 * UM)
    with pytest.warns(RuntimeWarning, match="paraxial"):
        fresnel_propagate(p.t, p, 193 * NM, 0.2)


# ----------------------------------------------------------------------
# OPC
# ----------------------------------------------------------------------
def test_opc_reduces_pattern_error():
    p = MaskPlane(3 * UM, 3 * UM, 192, 192)
    sys_ = ImagingSystem(Pupil(p, 193 * NM, 0.9), sigma=0.5, n_source=5)
    p.rectangle(-0.3 * UM, 0.4 * UM, 1.0 * UM, 0.16 * UM)
    p.rectangle(0.2 * UM, -0.1 * UM, 0.16 * UM, 0.9 * UM)
    target = p.t > 0.5

    result = run_pixel_opc(sys_, target, threshold=0.3, iterations=20, blur_nm=107.0)
    assert result.final_error < result.initial_error
    assert result.mask.dtype == bool


def test_opc_respects_the_bias_limit():
    """Corrections must stay inside the allowed growth region."""
    p = MaskPlane(3 * UM, 3 * UM, 192, 192)
    sys_ = ImagingSystem(Pupil(p, 193 * NM, 0.9), sigma=0.5, n_source=5)
    p.rectangle(0, 0, 0.2 * UM, 0.2 * UM)
    target = p.t > 0.5

    result = run_pixel_opc(sys_, target, iterations=10, max_bias_nm=50.0, blur_nm=107.0)
    from scipy.ndimage import binary_dilation

    bias_px = int(round(50.0 / (p.dx * 1e9)))
    allowed = binary_dilation(target, iterations=max(bias_px, 1))
    assert not np.any(result.mask & ~allowed)


def test_opc_returns_a_mask_not_an_intensity():
    """The original implementation returned the intensity map by mistake."""
    p = MaskPlane(2 * UM, 2 * UM, 128, 128)
    sys_ = ImagingSystem(Pupil(p, 193 * NM, 0.9), sigma=0.5, n_source=5)
    p.rectangle(0, 0, 0.3 * UM, 0.6 * UM)
    target = p.t > 0.5

    result = run_pixel_opc(sys_, target, iterations=5, blur_nm=107.0)
    assert result.mask.shape == target.shape
    assert set(np.unique(result.mask)) <= {False, True}


def test_pattern_error_counts_mismatches():
    a = np.array([[True, False], [True, True]])
    b = np.array([[True, True], [False, True]])
    assert pattern_error(a, b) == 2
    assert pattern_error(a, a) == 0


# ----------------------------------------------------------------------
# edge-fragment OPC
# ----------------------------------------------------------------------
def test_fragments_cover_every_boundary_pixel(plane):
    from litho.opc_edge import fragment_edges

    plane.rectangle(0, 0, 0.5 * UM, 0.3 * UM)
    target = plane.t > 0.5
    frags = fragment_edges(target, fragment_px=6)

    covered = np.zeros_like(target)
    for f in frags:
        covered[f.pixels[:, 0], f.pixels[:, 1]] = True

    from scipy.ndimage import binary_erosion

    boundary = target & ~binary_erosion(target)
    assert np.all(covered[boundary])


def test_fragment_length_is_capped(plane):
    from litho.opc_edge import fragment_edges

    plane.rectangle(0, 0, 1.2 * UM, 1.2 * UM)
    frags = fragment_edges(plane.t > 0.5, fragment_px=5)
    assert max(len(f.pixels) for f in frags) <= 5


def test_zero_bias_reproduces_the_target(plane):
    from litho.opc_edge import (
        _fragment_ownership,
        _signed_distance,
        build_biased_mask,
        fragment_edges,
    )

    plane.rectangle(-0.3 * UM, 0, 0.3 * UM, 0.6 * UM)
    plane.rectangle(0.3 * UM, 0, 0.2 * UM, 0.2 * UM)
    target = plane.t > 0.5

    frags = fragment_edges(target, 6)
    mask = build_biased_mask(
        _signed_distance(target),
        _fragment_ownership(target, frags),
        np.zeros(len(frags)),
    )
    assert np.array_equal(mask, target)


def test_uniform_bias_grows_and_shrinks(plane):
    from litho.opc_edge import (
        _fragment_ownership,
        _signed_distance,
        build_biased_mask,
        fragment_edges,
    )

    plane.rectangle(0, 0, 0.6 * UM, 0.6 * UM)
    target = plane.t > 0.5
    frags = fragment_edges(target, 6)
    sdf = _signed_distance(target)
    own = _fragment_ownership(target, frags)

    grown = build_biased_mask(sdf, own, np.full(len(frags), 3.0))
    shrunk = build_biased_mask(sdf, own, np.full(len(frags), -3.0))
    assert grown.sum() > target.sum() > shrunk.sum()


def test_chessboard_growth_keeps_corners_square(plane):
    """Euclidean distance would bevel the corners into an octagon."""
    from litho.opc_edge import (
        _fragment_ownership,
        _signed_distance,
        build_biased_mask,
        fragment_edges,
    )

    plane.rectangle(0, 0, 0.4 * UM, 0.4 * UM)
    target = plane.t > 0.5
    frags = fragment_edges(target, 6)
    grown = build_biased_mask(
        _signed_distance(target),
        _fragment_ownership(target, frags),
        np.full(len(frags), 3.0),
    )

    rows = np.nonzero(grown.any(axis=1))[0]
    cols = np.nonzero(grown.any(axis=0))[0]
    bbox = (rows[-1] - rows[0] + 1) * (cols[-1] - cols[0] + 1)
    assert grown.sum() == bbox  # a filled rectangle, no bevelled corners


def test_epe_sign_convention(plane):
    """Growing the mask must push the contour outward, raising EPE."""
    from litho.opc_edge import fragment_edges, measure_epe

    pupil = Pupil(plane, 193 * NM, 0.9)
    sys_ = ImagingSystem(pupil, sigma=0.5, n_source=5)

    plane.rectangle(0, 0, 0.4 * UM, 0.4 * UM)
    target = plane.t > 0.5
    frags = fragment_edges(target, 6)

    bigger = MaskPlane(2 * UM, 2 * UM, 128, 128)
    bigger.rectangle(0, 0, 0.5 * UM, 0.5 * UM)

    epe_nominal = np.mean(
        [measure_epe(sys_.aerial_image(target), f, 0.3) for f in frags]
    )
    epe_bigger = np.mean(
        [measure_epe(sys_.aerial_image(bigger.t > 0.5), f, 0.3) for f in frags]
    )
    assert epe_bigger > epe_nominal


def test_edge_opc_reduces_epe():
    from litho.opc_edge import run_edge_opc

    p = MaskPlane(3 * UM, 3 * UM, 192, 192)
    sys_ = ImagingSystem(Pupil(p, 193 * NM, 0.9), sigma=0.5, n_source=5)
    p.rectangle(-0.3 * UM, 0.4 * UM, 1.0 * UM, 0.16 * UM)
    p.rectangle(0.2 * UM, -0.1 * UM, 0.16 * UM, 0.9 * UM)
    target = p.t > 0.5

    result = run_edge_opc(sys_, target, iterations=12, fragment_nm=90)
    assert result.final_rms_epe < result.initial_rms_epe
    assert result.mask.dtype == bool


def test_oversized_fragments_cannot_correct():
    """Fragments longer than the features leave the mask essentially nominal.

    Both runs are scored on one fixed gauge.  Using each run's own control
    points would compare them on private curves: coarse fragments measure only
    the middles of long edges, where EPE is small even with no correction.
    """
    from litho.opc_edge import fragment_edges, measure_epe, run_edge_opc

    p = MaskPlane(3 * UM, 3 * UM, 192, 192)
    sys_ = ImagingSystem(Pupil(p, 193 * NM, 0.9), sigma=0.5, n_source=5)
    p.rectangle(-0.3 * UM, 0.4 * UM, 1.0 * UM, 0.16 * UM)
    p.rectangle(0.2 * UM, -0.1 * UM, 0.16 * UM, 0.9 * UM)
    target = p.t > 0.5

    pixel_nm = p.dx * 1e9
    gauge = fragment_edges(target, max(int(round(90 / pixel_nm)), 1))

    def rms(aerial):
        epe = np.array([measure_epe(aerial, f, 0.3) for f in gauge])
        return float(np.sqrt(np.mean(epe**2)) * pixel_nm)

    nominal = rms(sys_.aerial_image(target))
    coarse = rms(run_edge_opc(sys_, target, iterations=12, fragment_nm=2000).aerial)
    fine = rms(run_edge_opc(sys_, target, iterations=12, fragment_nm=90).aerial)

    assert fine < nominal          # a sane fragment length helps
    assert coarse >= nominal * 0.95  # oversized fragments cannot deform an edge
