"""Check the numerics against closed-form results.

This is what ``Te_sic.py`` was reaching for: it took the FFT of a step function
and plotted it against a rescaled frequency axis, but never compared the result
to the analytic sinc, so it could not tell whether the scaling was right.  Here
each check prints a quantitative error.

    python validate.py            # print results, save comparison plot
    python validate.py --show
"""

from __future__ import annotations

import argparse

import numpy as np

from litho.imaging import ImagingSystem, fresnel_propagate, screen_coordinates
from litho.optics import MaskPlane, Pupil

NM = 1e-9
UM = 1e-6


def single_slit_farfield(n: int = 4096):
    """Far field of a single slit against ``|sinc|^2``.

    A slit of width ``a`` gives ``I(u) / I(0) = sinc^2(a u / (lambda z))``
    with ``sinc(x) = sin(pi x) / (pi x)``.
    """
    L, a = 4e-3, 200e-6
    lam, z = 532 * NM, 2.0
    dx = L / n

    x = (np.arange(n) - n // 2) * dx
    t = (np.abs(x) <= a / 2).astype(float)

    k = 2 * np.pi / lam
    spectrum = np.fft.fftshift(np.fft.fft(t * np.exp(1j * k / (2 * z) * x**2)))
    numeric = np.abs(spectrum) ** 2
    numeric /= numeric.max()

    u = lam * z / L * (np.arange(n) - n // 2)
    analytic = np.sinc(a * u / (lam * z)) ** 2

    # Compare over the region carrying essentially all the energy.
    window = np.abs(u) < 8 * lam * z / a
    error = np.abs(numeric[window] - analytic[window]).max()
    return u, numeric, analytic, window, error


def double_slit_fringe_spacing():
    """Measured fringe pitch against ``lambda z / d``."""
    # The screen sampling is lambda*z/L, so the window is padded generously to
    # put enough samples across one fringe for the peaks to be locatable.
    L, n = 8e-3, 4096
    # The slit is kept narrow so the sinc envelope's first zero (lambda*z/a)
    # falls well outside the measurement window; crossing it flips the fringe
    # phase and corrupts the peak list.
    slit_w, sep = 31.25e-6, 300e-6
    lam, z = 532 * NM, 1.0

    plane = MaskPlane(L, L, n, n)
    plane.rectangle(-sep / 2, 0, slit_w, 2e-3)
    plane.rectangle(+sep / 2, 0, slit_w, 2e-3)

    field = fresnel_propagate(plane.t, plane, lam, z)
    u, _ = screen_coordinates(plane, lam, z)
    du = u[1] - u[0]
    cut = np.abs(field[n // 2]) ** 2

    centre = slice(n // 2 - 180, n // 2 + 180)
    seg, useg = cut[centre], u[centre]

    peaks = []
    for i in range(1, len(seg) - 1):
        if seg[i] > seg[i - 1] and seg[i] > seg[i + 1] and seg[i] > 0.05 * seg.max():
            # Parabolic interpolation for the sub-sample peak position.
            denom = seg[i - 1] - 2 * seg[i] + seg[i + 1]
            offset = 0.5 * (seg[i - 1] - seg[i + 1]) / denom if denom != 0 else 0.0
            peaks.append(useg[i] + offset * du)

    measured = float(np.mean(np.diff(peaks)))
    expected = lam * z / sep
    return measured, expected, abs(measured - expected) / expected


def clear_field_normalisation():
    """A fully clear mask must give unit intensity everywhere."""
    plane = MaskPlane(2 * UM, 2 * UM, 128, 128)
    pupil = Pupil(plane, 193 * NM, 0.9)
    results = {}
    for sigma in (0.0, 0.5):
        system = ImagingSystem(pupil, sigma=sigma, n_source=7)
        intensity = system.aerial_image(np.ones((128, 128)))
        results[sigma] = float(np.abs(intensity - 1.0).max())
    return results


def pupil_cutoff():
    """Features finer than the cut-off must lose all modulation."""
    plane = MaskPlane(4 * UM, 4 * UM, 512, 512)
    pupil = Pupil(plane, 193 * NM, 0.9)
    system = ImagingSystem(pupil, sigma=0.0)

    contrasts = {}
    # Pitch is set in whole pixels.  A pitch that is not an integer number of
    # samples is not periodic on the grid, and the resulting aliasing injects
    # spurious low frequencies that sail straight through the pupil.
    for pitch_px in (64, 32, 16):
        column = (np.arange(plane.Nx) % pitch_px) < pitch_px // 2
        grating = np.tile(column.astype(float), (plane.Ny, 1))
        img = system.aerial_image(grating)
        contrast = (img.max() - img.min()) / (img.max() + img.min())
        contrasts[round(pitch_px * plane.dx * 1e9)] = float(contrast)
    return contrasts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    from pathlib import Path

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path("output")
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print("1. Single slit far field vs analytic sinc^2")
    u, numeric, analytic, window, err = single_slit_farfield()
    print(f"   max absolute deviation : {err:.2e}   {'OK' if err < 5e-3 else 'FAIL'}")

    print("\n2. Double slit fringe spacing vs lambda*z/d")
    measured, expected, rel = double_slit_fringe_spacing()
    print(f"   measured {measured * 1e3:.4f} mm, expected {expected * 1e3:.4f} mm")
    print(f"   relative error         : {rel:.2e}   {'OK' if rel < 0.02 else 'FAIL'}")

    print("\n3. Clear-field normalisation (should be exactly 1)")
    for sigma, dev in clear_field_normalisation().items():
        print(f"   sigma={sigma}: max |I - 1| = {dev:.2e}   "
              f"{'OK' if dev < 1e-9 else 'FAIL'}")

    print("\n4. Pupil low-pass, lambda=193nm NA=0.9 (cut-off pitch 214 nm)")
    for pitch, contrast in pupil_cutoff().items():
        print(f"   pitch {pitch:4d} nm: contrast {contrast:.4f}")
    print("=" * 62)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(u[window] * 1e3, numeric[window], lw=2.5, label="FFT")
    ax.plot(u[window] * 1e3, analytic[window], "--", lw=1.2, label="sinc$^2$")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 2)
    ax.set_xlabel("screen position (mm)")
    ax.set_ylabel("normalised intensity")
    ax.set_title(f"Single-slit far field, max deviation {err:.1e}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "00_validation.png", dpi=130)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
