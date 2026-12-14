# Random circular-hole X-ray phase modulator

Generate continuous hole-center coordinates subject to hard wall and minimum
center-spacing constraints, rasterize an ideal pi-phase mask, and inspect its
two-dimensional diffraction and real-space correlations. All lengths inside
the Python API are in **micrometers**. The CLI uses nm for hole size, spacing,
and raster pixels, and um for the overall extent.

Completed reference runs: [HTML report with embedded figures](results/REPORT.html),
[results and interpretation](results/REPORT.md),
[density comparison](results/density_comparison.png).

These reference links point to generated files in the local, Git-ignored
`results/` directory. They are not included in a source-only clone.

Regenerate the standalone HTML from the saved Markdown and figures with
`uv run --locked modulator-report`. This performs
no new simulation and embeds the figures and linked data attachments. It
requires an existing `results/REPORT.md` and its referenced assets; use
`--source` and `--output` to render another saved Markdown report.

The default design is **10 x 10 um, 300 nm diameter, minimum 450 nm
center-to-center distance, 10 nm pixels, and at least 30% hole area**. This
requires 425 holes and gives 30.0415% continuous hole area. The minimum edge
gap is 150 nm. Changing density changes the integer count, rounded upward;
it does not change hole diameter or silently relax the spacing.

## Project environment (uv)

This directory is a self-contained uv project with its own `.venv`. Python
**3.14.8** is pinned in `.python-version`; `pyproject.toml` declares the project
and dependencies, and `uv.lock` records the resolved package versions and
hashes. The existing source files and results retain their paths.

The default `gpu` dependency group installs JAX with CUDA 13 support on Linux
x86-64, including its CUDA runtime libraries. The host must supply a compatible
NVIDIA driver. The [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
specifies driver 580 or newer for CUDA 13. GPU 0 is used by default; select
another allocated GPU with `CUDA_VISIBLE_DEVICES` when appropriate.

Run these commands from this project directory; shell activation is optional:

```bash
cd /gpfs/exfel/data/scratch/kkonstantin/Projects/Modulator_design

# Install exactly the locked project dependencies into this directory's .venv.
uv sync --locked

# Check which Python and JAX devices the project uses.
uv run --locked python -c 'import sys, jax; print(sys.executable); print(jax.devices())'

# Default 30% reference. Choose a fresh output directory for each run.
uv run --locked modulator-design \
  --config example_config.json --output results/my_30pct

# Compare densities, with a bounded search at each density.
uv run --locked modulator-design \
  --sweep-fill 0.25 0.30 0.32 0.35 0.38 0.40 --output results/my_sweep

# Explicit count and a different rectangular extent; radius is also accepted.
uv run --locked modulator-design \
  --width-um 12 --height-um 8 --radius-nm 150 --count 400 \
  --separation-nm 450 --pixel-nm 10 --output results/rectangle

# Longer sampling and finer reciprocal-space sampling of the finite aperture.
uv run --locked modulator-design \
  --fill-fraction 0.30 --burn-sweeps 20000 --sample-sweeps 20000 \
  --snapshots 40 --pad-factor 2 --output results/long_padded

# CPU calculation using the same installed environment.
uv run --locked modulator-design \
  --backend numpy --fill-fraction 0.30 --output results/cpu

# Regenerate the existing HTML report; no new simulations.
uv run --locked modulator-report

uv run --locked python -B -m unittest discover -s tests -v
uv run --locked python -B tests/validate_saved_results.py
```

The original script commands also work, for example
`uv run --locked python -B design_modulator.py --help`, or invoke
`.venv/bin/python` directly. To activate manually, use `source .venv/bin/activate`.
`uv run` selects the project environment without activation.

For an installation without CUDA dependencies, use `uv sync --locked --no-group gpu`
and keep `--no-group gpu` on subsequent `uv run` commands. For example:
`uv run --locked --no-group gpu modulator-design --backend numpy --output results/cpu_only`.
A plain `uv sync --locked` restores the default GPU dependencies.

The original `SPI_VAE/.venv` was used to generate the historical reference
results and is not used or modified by this project's uv setup. Those results
retain their original software metadata and reproduction commands. Scientific
library versions in the new environment are pinned by `uv.lock`; reruns may
differ slightly from the historical environment. Application caches stay under
this project's `.cache` directory.

The project layout is:

```text
Modulator_design/
├── pyproject.toml          # Package metadata, dependencies, and CLI commands
├── uv.lock                 # Exact dependency resolution
├── .python-version         # Python 3.14.8
├── .venv/                  # Local environment, ignored by Git
├── modulator/              # Geometry, sampling, analysis, and report modules
├── design_modulator.py     # Existing design CLI
├── build_html_report.py    # Existing HTML report generator
├── example_config.json
├── tests/
├── docs/
└── results/                # Generated designs and reports, ignored by Git
```

Keep `pyproject.toml`, `uv.lock`, and `.python-version` together when sharing the
source. The environment, caches, packaging outputs, and generated `results/`
are ignored by `.gitignore` and remain available on the local filesystem.

`--help` lists all parameters. JSON keys use the argument names with underscores,
as shown in `example_config.json`. Explicit CLI options override JSON; specifying
`--count` replaces a configured fill fraction, for example. Radius and diameter
are alternatives, as are count, area fraction, and a density sweep. Width and
height override the square side separately. Extents must be integer multiples
of the requested pixel size. Existing nonempty output directories are refused.

For a difficult dense case, increase `--init-attempts` and `--relax-steps` to
search for feasible starts, then increase burn-in and production sweeps to
investigate equilibration. A sweep records failures and continues. Its exit
code is 0 if any target succeeded; inspect `sweep_summary.json` for every target.
An all-failed search returns 2. Failure is not a proof of geometric impossibility.

## What randomness means here

The sampling target is uniform probability density on all valid continuous
center-coordinate configurations at fixed N. This is the maximum differential
entropy model relative to ordinary coordinate volume given the explicit hard
constraints. It is an approximate numerical sampler, not a certificate of
maximal randomness. Uniform spatial intensity, equal nearest-neighbor spacing,
and uniform probability over configurations are different objectives.

1. Generate independent uniform random center sets. There is **no lattice
   initializer** and no lattice fallback.
2. JAX compiles a batch of independent soft-overlap relaxations on the GPU.
   A short bounded L-BFGS-B polish on CPU finds strictly valid starts.
3. Hard-core Metropolis sampling removes initialization bias to the extent
   allowed by mixing: a symmetric local displacement is mixed with a 5%
   uniform global relocation. Moves outside the center rectangle or closer
   than the required spacing are rejected. A spatial linked-cell list speeds
   neighbor checks. Each sweep is N random-index move attempts.
4. Step size adapts during burn-in only, then stays fixed. The first feasible
   starts are used; final samples are not selected by a spectral beauty score.

Numba compiles sequential acceptance/rejection on the CPU. Batching those
dependent moves into simultaneous conflicting updates would change the sampling
law. JAX is used where batching is efficient: dense random-start relaxation,
batch image FFTs, and center-spectrum evaluations. The initial test detected
two RTX PRO 6000 Blackwell GPUs; the default device is GPU 0. This implementation
batches on one device; it does not claim multi-GPU sharding. JAX memory
preallocation is disabled by default. NumPy mode requires no JAX import.
JAX relaxation and Fourier analysis explicitly enable double precision.

At high packing fractions, hard disks develop local and eventually extended
order even in the equilibrium maximum-entropy model. See
[Bernard and Krauth, 2011](https://arxiv.org/abs/1102.4094).
Consequently, demanding 38–40% hole coverage while preserving a 450 nm center
distance can conflict with weak spatial correlations. The infinite-plane
triangular-packing hole fraction is
`pi/(2*sqrt(3)) * (diameter/separation)^2 = 40.31%` for this ratio. This is an
asymptotic ordered reference, **not a rigorous upper bound for a finite square**.
The implementation only rejects counts outright using a conservative finite
exclusion-disk area bound; otherwise it attempts the search.

## Optical model and interpreting the FFT

Within the aperture, `t(x,y) = -1 + 2*h(x,y)`, where h is the union of circular
holes sampled at pixel centers. Vacuum holes have amplitude +1, and the solid
has amplitude exp(i*pi) = -1. Thus `abs(t)**2 = 1` throughout the aperture:
this is a pure phase modulator, not an absorbing amplitude mask. The model
assumes uniform coherent illumination and neglects absorption and material
dispersion. Continuous coordinates, not raster pixels, define the fabrication
geometry; sampling on 10 nm pixels introduces a small area error.

For M original image pixels and P padded image pixels:

```python
amplitude = fftshift(fft2(t, s=padded_shape)) / sqrt(M * P)
power = abs(amplitude)**2
```

`sum(power) = mean(abs(t)**2) = 1`. Padding inserts zeros outside the finite
aperture; no holes wrap across the aperture boundaries. At padding factor 1,
the FFT samples frequencies spaced by 1/L: the constant square background
contributes only to the sampled DC mode. Use factor 2 or more to resolve the
finite square's forward lobe and sidelobes between those frequencies. Zero
padding interpolates reciprocal-space sampling and adds no spatial resolution.
At factor 1 the forward-mode fraction is `(2*f_pixel - 1)**2`; near 30% hole
area this is about 16%, leaving about 84% in other sampled modes. For a padded
FFT the single DC-pixel power is smaller; it is not the integrated forward-lobe
power. `unpad_forward_mode_fraction` is kept distinct in the metrics.

Both raw and mean-subtracted optical diffraction are saved. Circular holes
produce a radial form factor, including a first zero near 4.07 cycles/um for
300 nm holes. A broad ring is not automatically a crystalline Bragg peak;
look at its angular structure, radial width, and independent realizations.
The separate continuous-center structure factor removes the hole form factor
and subtracts the known finite-window uniform mean:

```text
rho(f) = sum_j exp(-2*pi*i*f.r_j)
w(f) = normalized Fourier transform of the rectangle accessible to centers
S_connected = abs(rho - N*w)**2 / N
S_normalized = S_connected / (1 - abs(w)**2)    # away from DC
```

For fixed-N independent uniform centers the last image has expectation one
away from DC. This window correction is a diagnostic reference convention;
the optical FFT remains the actual phase-mask transform. All axes use
**cycles/um**, so q in rad/um is `2*pi*f`. Photon energy/wavelength and detector
distance are needed to convert these to scattering angles or detector pixels.

## Other ways to estimate correlations

- **Pair correlation g(r)** locates exclusion, neighbor shells, and the decay
  of positional oscillations. Rectangular translation weights correct the
  finite window; fixed-N normalization gives independent centers a baseline 1.
- **Ripley K and L−r** integrate correlations over scale. They complement,
  rather than replace, g(r). Baselines are K=pi*r² and L−r=0 for independent
  centers. See the [spatstat spatial-dependence notes](https://spatstat.org/Aalborg2022/notes/notes03.html).
- **Sixfold bond order**, both `abs(mean(psi6))` and `mean(abs(psi6))`, distinguishes
  coherent alignment from differently oriented local crystallites. Here bonds
  use the six nearest neighbors rather than a Delaunay tessellation. Low global
  order can coexist with strong local order.
- **Angular spectrum harmonics m=2,4,6,12** and peak/radial-mean ratios retain
  directional information that radial averaging would hide. A maximum from a
  single speckle realization is descriptive, not a significance test.
- **Nearest-neighbor distributions** reveal tight packing and irregular gaps;
  they alone do not detect long-range order, and boundaries affect the curve.
- **Window number variance/Fano factor** measures fluctuations at several
  scales. The displayed reference comes from independent uniform patterns
  using exactly the same translated-window estimator. The simple binomial
  formula for joint pattern/window counts is not its baseline. Do not infer
  hyperuniformity from one finite image.
- **Linear amplitude autocovariance**, corrected for decreasing overlap at
  large lags, reveals directional and radial structure in real space. It uses
  a stride of two pixels for this diagnostic; the saved phase mask and optical
  FFT retain the full requested resolution.

Independent patterns without the hard separation can contain overlapping
holes. They are mathematical references only, not candidate optical masks.
Hard-core snapshots provide the matched constrained reference. Snapshots from
one chain remain correlated; 10–90% envelopes are descriptive and are not
formal confidence intervals or p-values. For publication-level inference,
use many independent chains, longer-run convergence checks, and predeclared
Monte Carlo/global-envelope statistics under a clearly stated null model.

## Saved files and Python use

Each successful density contains:

- `summary.json`, `settings.json`, `initialization.json`, `traces.json`:
  geometry, sampler settings, software/device information, scalar diagnostics,
  and sampling traces. Success means geometrical validity, not certified mixing.
- `sampling.npz`: final centers `(chains, N, 2)` and production snapshots
  `(chains, snapshots, N, 2)`, in um.
- `reference_statistics.npz`: diagnostic reference realizations and envelopes.
- `chain_00/centers_um.csv` and `layout.svg`: continuous design coordinates and
  exact circles. CSV origin is lower left; SVG renders the same geometry with
  its y-axis convention. SVG physical dimensions use mm (SVG has no um unit),
  and viewBox coordinates use um. Black is pi-phase solid; white is vacuum.
- Per-chain `design.npz`: `centers_um`, int8 `transfer` (+1/−1), complex64
  normalized Fourier `amplitude`, full-precision `power`, `fluctuation_power`,
  `fx_per_um`, `fy_per_um`, and `pixel_um`.
- Per-chain `diagnostics.npz`, `pair_statistics.csv`, `metrics.json`,
  `optics.png`, and `statistics.png`. `g_r` uses bin midpoints; K and L use
  upper bin edges, both saved explicitly. Lag arrays use um.

Sweeps also save `sweep_summary.json` and `density_comparison.png`. Each sweep
directory includes an index so targets that round to the same N remain
separate. Failed targets get `failure.json` and no invalid mask.

```python
from modulator import Geometry, generate_designs
from modulator.analysis import rasterize, diffraction

g = Geometry(width_um=10, height_um=10, diameter_um=0.3,
             separation_um=0.45, pixel_um=0.01, fill_fraction=0.30)
batch = generate_designs(g, chains=3, seed=42, use_jax=True)
t = rasterize(batch.centers, g)
fft = diffraction(t, pixel_um=g.pixel_um, pad_factor=2, backend="jax")

# Reload a design without any new sampling.
import numpy as np
with np.load("results/reference_30pct/chain_00/design.npz") as data:
    transfer = data["transfer"]
    padded_fft = diffraction(transfer, pixel_um=0.01, pad_factor=2, backend="jax")
```

JAX batching and key-handling background:
[JAX transformations](https://docs.jax.dev/en/latest/quickstart.html),
[JAX fft2](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.fft.fft2.html).
