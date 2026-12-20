"""Compare pixel-flipping OPC against edge-fragment OPC.

    python compare.py
    python compare.py --n 512
    python compare.py --defocus 150 --show

Both methods run on the same target, the same imaging model and the same bias
limit.  They optimise different objectives, so both are scored on the same four
metrics using one shared set of control points extracted from the target:

pixel error
    Mis-printed pixels.  What the pixel method minimises directly.
RMS / max EPE
    Edge placement error at the control points.  What production OPC is signed
    off on, because it maps to device parameters like gate length.
mask perimeter
    Proxy for mask write cost and mask-rule-check risk.  Neither method has a
    term controlling this, but only one of them keeps it under control.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from litho import figure
from litho.imaging import ImagingSystem
from litho.layouts import NM, UM, build_target
from litho.metrics import mask_perimeter, pattern_error
from litho.opc_edge import fragment_edges, measure_epe, run_edge_opc
from litho.opc_pixel import run_pixel_opc
from litho.optics import MaskPlane, Pupil


def score(name, mask, aerial, target, fragments, threshold, pixel_nm, seconds):
    """Measure one mask against the shared gauge."""
    printed = aerial >= threshold
    epe = np.array([measure_epe(aerial, f, threshold) for f in fragments])
    epe_nm = epe * pixel_nm
    return {
        "name": name,
        "mask": mask,
        "target": target,
        "aerial": aerial,
        "printed": printed,
        "pixel_error": pattern_error(printed, target),
        "epe": epe_nm,
        "rms_epe": float(np.sqrt(np.mean(epe_nm**2))),
        "max_epe": float(np.abs(epe_nm).max()),
        "perimeter": mask_perimeter(mask),
        "seconds": seconds,
    }


def sweep_fragment_length(system, target, fragments, threshold, pixel_nm, lengths,
                          gain, iterations, max_bias_nm):
    """Score edge OPC at several fragment lengths against one fixed gauge.

    Using each run's own fragments as the gauge would grade every run on its
    own curve: longer fragments mean fewer, coarser control points and a
    flattering score.  The gauge here is fixed and independent of the
    fragmentation being tested.
    """
    results = []
    for length in lengths:
        r = run_edge_opc(
            system, target, threshold=threshold, iterations=iterations,
            fragment_nm=length, gain=gain, max_bias_nm=max_bias_nm,
        )
        epe = np.array(
            [measure_epe(r.aerial, f, threshold) for f in fragments]
        ) * pixel_nm
        results.append(
            {
                "length": length,
                "rms": float(np.sqrt(np.mean(epe**2))),
                "max": float(np.abs(epe).max()),
                "n_fragments": len(r.fragments),
            }
        )
    return results


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wavelength", type=float, default=193.0, help="nm")
    p.add_argument("--na", type=float, default=0.90)
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--defocus", type=float, default=0.0, help="nm")
    p.add_argument("--threshold", type=float, default=0.30)
    p.add_argument("--extent", type=float, default=3.0, help="um")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--pixel-iterations", type=int, default=30)
    p.add_argument("--edge-iterations", type=int, default=15)
    p.add_argument("--fragment", type=float, default=90.0, help="nm")
    p.add_argument("--max-bias", type=float, default=120.0, help="nm")
    p.add_argument("--sweep", action="store_true",
                   help="also sweep fragment length")
    p.add_argument("--show", action="store_true")
    p.add_argument("--outdir", type=Path, default=Path("output"))
    return p.parse_args()


def main() -> None:
    import matplotlib

    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt


    args.outdir.mkdir(parents=True, exist_ok=True)

    plane = MaskPlane(args.extent * UM, args.extent * UM, args.n, args.n)
    pupil = Pupil(plane, args.wavelength * NM, args.na, defocus=args.defocus * NM)
    system = ImagingSystem(pupil, sigma=args.sigma, n_source=7)
    build_target(plane)
    target = plane.t > 0.5

    pixel_nm = plane.dx * 1e9
    fragment_px = max(int(round(args.fragment / pixel_nm)), 1)
    fragments = fragment_edges(target, fragment_px)

    print(plane)
    print(pupil)
    print(
        f"sigma={args.sigma}, threshold={args.threshold}, "
        f"{len(fragments)} control points at <= {args.fragment:.0f} nm\n"
    )

    # ---- uncorrected reference -----------------------------------------
    t0 = time.perf_counter()
    aerial0 = system.aerial_image(target)
    nominal = score(
        "No OPC", target, aerial0, target, fragments,
        args.threshold, pixel_nm, time.perf_counter() - t0,
    )

    # ---- pixel flipping --------------------------------------------------
    print("running pixel-flipping OPC ...")
    t0 = time.perf_counter()
    pixel_result = run_pixel_opc(
        system,
        target,
        threshold=args.threshold,
        iterations=args.pixel_iterations,
        blur_nm=0.5 * args.wavelength / args.na,
        max_bias_nm=args.max_bias,
    )
    pixel = score(
        "Pixel OPC", pixel_result.mask, pixel_result.aerial, target,
        fragments, args.threshold, pixel_nm, time.perf_counter() - t0,
    )
    print(f"  best at iteration {pixel_result.best_iteration}")

    # ---- edge fragments ---------------------------------------------------
    print("running edge-fragment OPC ...")
    t0 = time.perf_counter()
    edge_result = run_edge_opc(
        system,
        target,
        threshold=args.threshold,
        iterations=args.edge_iterations,
        fragment_nm=args.fragment,
        gain=0.35,
        max_bias_nm=args.max_bias,
    )
    edge = score(
        "Edge OPC", edge_result.mask, edge_result.aerial, target,
        fragments, args.threshold, pixel_nm, time.perf_counter() - t0,
    )
    print(f"  best at iteration {edge_result.best_iteration}\n")

    # ---- scoreboard --------------------------------------------------------
    rows = [nominal, pixel, edge]
    width = 63
    print("=" * width)
    print(
        f"{'method':<12}{'px error':>10}{'RMS EPE':>10}{'max EPE':>10}"
        f"{'perimeter':>11}{'runtime':>10}"
    )
    print(f"{'':<12}{'':>10}{'(nm)':>10}{'(nm)':>10}{'(px)':>11}{'(s)':>10}")
    print("-" * width)
    for r in rows:
        print(
            f"{r['name']:<12}{r['pixel_error']:>10d}{r['rms_epe']:>10.2f}"
            f"{r['max_epe']:>10.2f}{r['perimeter']:>11d}{r['seconds']:>10.1f}"
        )
    print("=" * width)

    scale = pixel_nm / np.sqrt(12)
    print(
        f"\nGrid quantisation scale: {scale:.2f} nm "
        f"(pixel {pixel_nm:.2f} nm / sqrt(12))."
    )
    print(
        "Edge OPC lands near this and its residual EPE scales with pixel size,\n"
        "so it is grid-limited rather than algorithm-limited -- try --n 512.\n"
        "Note this is a scale estimate, not a hard bound: the contour responds\n"
        "sub-linearly to a one-pixel mask bias, so RMS EPE can fall below it."
    )

    # ---- optional fragment-length sweep -----------------------------------
    if args.sweep:
        lengths = [50, 70, 90, 110, 130, 160, 200, 250]
        print("\nfragment length sweep (fixed gauge)")
        print(f"{'length nm':>10}{'fragments':>11}{'RMS EPE':>10}{'max EPE':>10}")
        sweep = sweep_fragment_length(
            system, target, fragments, args.threshold, pixel_nm, lengths,
            0.35, max(args.edge_iterations, 25), args.max_bias,
        )
        for row in sweep:
            print(
                f"{row['length']:>10}{row['n_fragments']:>11}"
                f"{row['rms']:>10.2f}{row['max']:>10.2f}"
            )
        best = min(sweep, key=lambda r: r["rms"])
        interaction = args.wavelength / args.na
        print(
            f"best at {best['length']} nm = "
            f"{best['length'] / interaction:.2f} x lambda/NA "
            f"({interaction:.0f} nm)"
        )
        figure.draw_fragment_sweep(sweep, interaction, nominal["rms_epe"]).savefig(
            args.outdir / "07_fragment_sweep.png", dpi=130
        )

    fig = figure.draw_method_comparison(
        rows, plane, args.threshold, pixel_result, edge_result
    )
    fig.savefig(args.outdir / "06_method_comparison.png", dpi=110)
    print(f"\nfigure written to {(args.outdir / '06_method_comparison.png').resolve()}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
