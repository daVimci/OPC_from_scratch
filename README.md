# litho-opc

[![Built with Claude](https://img.shields.io/badge/built%20with-Claude-d97757)](https://claude.ai)

Scalar imaging and optical proximity correction for 193 nm projection
lithography, written from scratch with NumPy and SciPy. Two OPC algorithms —
pixel flipping and edge-fragment biasing — are implemented and scored against
each other on a shared gauge.

Numerical results are checked against closed-form solutions (single-slit
`sinc²`, double-slit fringe pitch, pupil cut-off frequency), and 27 tests run
in CI on Python 3.10 / 3.11 / 3.12.

![Method comparison](docs/images/method_comparison.png)


## Installation

```
git clone https://github.com/USERNAME/litho-opc.git
cd litho-opc
pip install -e ".[dev]"
```

## Running

```bash
litho-validate              # numerical checks against closed-form results
litho-demo                  # imaging + pixel-flipping OPC
litho-compare               # the two OPC methods head to head
litho-compare --sweep       # plus a fragment-length sweep
litho-compare --n 384 --defocus 150
pytest                      # 27 tests
```

## Use as a library

```python
from litho import ImagingSystem, MaskPlane, Pupil, run_edge_opc

plane = MaskPlane(3e-6, 3e-6, 256, 256)           # 3 µm window
plane.rectangle(x0=0, y0=0, lx=0.16e-6, ly=1e-6)  # 160 nm line

pupil = Pupil(plane, wavelength=193e-9, NA=0.9)
system = ImagingSystem(pupil, sigma=0.5)          # partial coherence

aerial = system.aerial_image(plane.t > 0.5)       # clear field normalises to 1
result = run_edge_opc(system, plane.t > 0.5, threshold=0.3)
print(result.final_rms_epe)
```

## Package layout

```
src/litho/
├── optics.py      MaskPlane (sampling grid, shapes), Pupil (NA, defocus, immersion)
├── imaging.py     ImagingSystem (Abbe partial coherence), fresnel_propagate
├── opc_pixel.py   run_pixel_opc: pixel flipping
├── opc_edge.py    run_edge_opc: edge fragments, EPE driven
├── metrics.py     pattern_error, mask_perimeter (scoring shared by both methods)
├── figure.py      plotting; every function builds and returns its own Figure
├── layouts.py     reference layout (demo, compare and tests share one geometry)
└── cli/           three entry points: demo, compare, validate
```

## Physical model

**Imaging** is a 4f projection system: mask → pupil low-pass → wafer. The pupil
plane *is* the exact Fourier plane, so there is no Fresnel quadratic phase here.
Partial coherence uses an Abbe source sum:

```
I(r) = Σ_s w_s · | IFFT( FFT(t) · P(f + f_s) ) |²
```

Normalisation is physical: a fully clear mask gives `I = 1`, so a threshold of
0.3 means 30% of the clear-field dose.

**Free-space diffraction** (`fresnel_propagate`) is where the quadratic phase
belongs, and is used for ordinary diffraction patterns. It warns when the
observation window subtends more than 20°, because the paraxial approximation
has stopped being valid there.

All computation stays in `fftfreq` ordering; shifting happens only for display.

## Numerical validation

Output of `litho-validate`:

| Check | Result |
|---|---|
| Single-slit far field vs `sinc²` | max deviation 7.9e-04 |
| Double-slit fringe pitch vs λz/d | relative error 1.2e-03 |
| Clear-field intensity = 1 | deviation 0 (σ=0), 4.4e-16 (σ=0.5) |
| Pupil low-pass (cut-off pitch 214 nm) | 500 nm→1.00, 250 nm→1.00, 125 nm→0.00 |

## The two OPC methods

`litho-demo` runs pixel flipping only (`run_pixel_opc`); `litho-compare` runs
both. Note that `measure_epe()`, although it lives in `opc_edge.py`, is a
standalone gauge not tied to either algorithm — the RMS EPE reported for pixel
flipping below was measured with it, even though that algorithm optimises
mis-printed pixel count instead.

Pixel flipping nudges a grey-level mask pixel by pixel. Edge fragmentation cuts
the target polygon edges into pieces, gives each piece one scalar bias, and
drives that bias from the edge placement error measured at a control point:
`bias -= gain · EPE`. Because a fragment moves as a rigid unit, the result stays
a clean Manhattan polygon.

λ=193 nm, NA=0.9, σ=0.5, threshold 0.3, 3 µm window at 256×256:

| Method | Pixel error | RMS EPE | max EPE | Perimeter | Runtime |
|---|---|---|---|---|---|
| No OPC | 219 | 8.38 nm | 27.59 nm | 830 px | — |
| Pixel flipping | 142 | 4.53 nm | 20.60 nm | 888 px | 1.3 s |
| Edge fragments | 149 | **3.10 nm** | **10.80 nm** | 942 px | 0.7 s |

Pixel error is comparable between the two, but the edge method halves the max
EPE and reaches 3.4 nm RMS after a single iteration where pixel flipping needs
more than 20. EPE is the metric production OPC is signed off on, because it maps
directly to device parameters such as gate length.

Perimeter **failed to separate the two** (942 vs 888), contrary to expectation.
Pixel flipping uses a wide Gaussian blur and so does not produce ragged edges in
the first place, while the serifs and hammerheads the edge method grows are
legitimate perimeter. The metric has no discriminating power on this layout.

### Fragment length is the main design knob

![Fragment length sweep](docs/images/fragment_sweep.png)

Swept on a 384×384 grid against a fixed gauge (90 nm control points, independent
of the fragmentation under test):

| Fragment length | 50 | 70 | **90** | 110 | 130 | 160 | 200 | 250 nm |
|---|---|---|---|---|---|---|---|---|
| RMS EPE | 2.89 | 2.18 | **2.13** | 2.26 | 3.79 | 6.01 | 6.58 | 7.96 nm |

The curve is U-shaped, with an optimum near 90 nm ≈ 0.42 λ/NA. The two sides
fail for opposite reasons: beyond roughly 130 nm a fragment is longer than the
optical interaction distance, so rigid motion cannot deform an edge at all and
RMS EPE returns to the uncorrected 8 nm by 250 nm; below roughly 70 nm
neighbouring fragments compete for the same photons and oscillate.

### Accuracy is grid-limited

The achieved RMS EPE scales with pixel size (11.72 nm pixel → about 2.8 nm;
7.81 nm → about 1.6 nm), so the bottleneck is grid quantisation rather than the
algorithm — the direct analogue of mask grid snapping in a real process. The
scale is roughly pixel/√12, but **this is an estimate, not a hard bound**: EPE
measures the position of the aerial-image contour, which responds sub-linearly
to a one-pixel mask bias, so measured values can fall below it.



## References

The algorithms are all standard methods; no existing implementation was copied:

- Goodman, *Introduction to Fourier Optics* — Fresnel propagation
- Mack, *Fundamental Principles of Optical Lithography* — constant-threshold
  resist model
- Wong, *Optical Imaging in Projection Microlithography* (SPIE) — Abbe source sum
- Poonawala & Milanfar, "Mask Design for Optical Microlithography—An Inverse
  Imaging Problem," *IEEE Trans. Image Processing* 16(3), 2007 — pixel-based OPC
  (`opc_pixel.py` is a simplified heuristic version of this idea, not an
  implementation of the paper)

## AI collaboration statement

This project was built by **Wade (Chia-Wei Wei) in collaboration with Anthropic
Claude**.

**Division of work**: project direction, physical requirements, design decisions
and acceptance were mine; the implementation, numerical debugging and test suite
were written by Claude and reviewed by me. The starting point was a set of
diffraction/OPC scripts I had written myself (see the next section); the current
code is a rewrite on that basis.

**Originality**: all source code here was written for this project; no code was
copied from any existing library or project. The algorithms implemented are
standard published methods (Fourier optics, Abbe imaging, the
constant-threshold resist model, pixel-based and edge-fragment OPC), credited in
the References section above. `opc_pixel.py` takes its idea from Poonawala &
Milanfar (2007) but is a simplified heuristic rather than an implementation of
that paper, which derives the cost-function gradient analytically where this
code substitutes a Gaussian-blurred error.

The only third-party code is the dependencies declared in `pyproject.toml`:
NumPy, SciPy and Matplotlib.

**Verification**: numerical results are checked against closed-form solutions
(see Numerical validation) and covered by 27 tests in CI. Every number in the
tables above is actual program output, not an estimate.

## Project origin

This began as five scripts of my own (`setup.py`, `operate.py`, `figure.py`,
`Te_sic.py`, `test.py`) implementing Fresnel diffraction and a first attempt at
an OPC loop. The rewrite fixed several fundamental problems: the projection
imaging and free-space propagation models had been conflated; intensity
normalisation varied with grid size, so the threshold could not be calibrated;
and the original OPC loop only ever added mask material and returned an
intensity map rather than the corrected mask.

## Licence

MIT
