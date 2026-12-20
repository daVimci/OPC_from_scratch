"""Runnable demo: build a mask, image it, correct it, plot the result.

    python main.py                 # default 193 nm / NA 0.9 / sigma 0.5 run
    python main.py --defocus 100   # 100 nm defocus
    litho-demo --no-opc        # forward simulation only
    python main.py --show          # open windows instead of only saving PNGs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

from litho import figure
from litho.imaging import ImagingSystem, fresnel_propagate
from litho.layouts import NM, UM, build_target
from litho.opc_pixel import run_pixel_opc
from litho.optics import MaskPlane, Pupil


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wavelength", type=float, default=193.0, help="nm")
    p.add_argument("--na", type=float, default=0.90)
    p.add_argument("--sigma", type=float, default=0.5, help="partial coherence")
    p.add_argument("--defocus", type=float, default=0.0, help="nm")
    p.add_argument("--threshold", type=float, default=0.30, help="resist level")
    p.add_argument("--extent", type=float, default=3.0, help="window size, um")
    p.add_argument("--n", type=int, default=256, help="samples per side")
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--no-opc", action="store_true")
    p.add_argument("--show", action="store_true")
    p.add_argument("--outdir", type=Path, default=Path("output"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.outdir.mkdir(parents=True, exist_ok=True)

    # ---- optics -------------------------------------------------------
    plane = MaskPlane(args.extent * UM, args.extent * UM, args.n, args.n)
    pupil = Pupil(
        plane,
        wavelength=args.wavelength * NM,
        NA=args.na,
        defocus=args.defocus * NM,
    )
    system = ImagingSystem(pupil, sigma=args.sigma, n_source=7)

    print(plane)
    print(pupil)
    print(f"{system.n_source_points} source points, sigma = {args.sigma}")
    print(f"pixel size {plane.dx * 1e9:.1f} nm, "
          f"Rayleigh half-pitch {pupil.rayleigh_resolution * 1e9:.1f} nm\n")

    build_target(plane)
    target = plane.t > 0.5

    # ---- forward simulation -------------------------------------------
    aerial = system.aerial_image(target)
    print(f"aerial image: min {aerial.min():.3f}, max {aerial.max():.3f}")

    figure.draw_mask(target, plane, title="Target layout").savefig(
        args.outdir / "01_mask.png", dpi=130
    )
    figure.draw_aerial_image(
        aerial, plane, threshold=args.threshold, target=target
    ).savefig(args.outdir / "02_aerial.png", dpi=130)

    # ---- free-space diffraction, for reference -------------------------
    # Deliberately a separate, millimetre-scale grid: propagating the 3 um
    # lithography window to a screen would put the first diffraction order at
    # ~80 degrees, where the paraxial Fresnel approximation is meaningless.
    demo_plane = MaskPlane(2e-3, 2e-3, 1024, 1024)
    demo_plane.rectangle(x0=-150e-6, y0=0, lx=60e-6, ly=600e-6)
    demo_plane.rectangle(x0=+150e-6, y0=0, lx=60e-6, ly=600e-6)
    lam_vis, z = 532 * NM, 1.0
    field = fresnel_propagate(demo_plane.t, demo_plane, lam_vis, z)
    figure.draw_diffraction_pattern(
        field, demo_plane, lam_vis, z, zoom=0.25
    ).savefig(args.outdir / "03_diffraction.png", dpi=130)

    # ---- OPC ------------------------------------------------------------
    if not args.no_opc:
        blur_nm = 0.5 * args.wavelength / args.na
        result = run_pixel_opc(
            system,
            target,
            threshold=args.threshold,
            iterations=args.iterations,
            step=0.15,
            blur_nm=blur_nm,
            max_bias_nm=120.0,
            verbose=True,
        )
        print(
            f"\nbest at iteration {result.best_iteration}: "
            f"{result.initial_error} -> {result.final_error} mis-printed pixels "
            f"({result.improvement:.1%} improvement)"
        )

        figure.draw_opc_summary(result, plane, system, args.threshold).savefig(
            args.outdir / "04_opc_summary.png", dpi=110
        )
        figure.draw_error_history(result).savefig(
            args.outdir / "05_opc_convergence.png", dpi=130
        )

    print(f"\nfigures written to {args.outdir.resolve()}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
