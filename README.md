# Random circular-hole X-ray phase modulator

Design a square or rectangular X-ray phase modulator containing circular holes
with a configurable diameter, count or area fraction, and minimum center
spacing. The program samples constrained random arrangements, calculates their
two-dimensional diffraction, and exports layouts and spatial-correlation
statistics.

The default design is a **10 × 10 µm square with 300 nm diameter holes,
450 nm minimum center spacing, 10 nm pixels, and at least 30% hole area**.
This requires 425 holes and gives 30.0415% continuous hole area, with a minimum
edge-to-edge gap of 150 nm.

## Installation

The commands below use a Linux shell. You need Git and internet access for the
initial installation. GPU execution additionally requires a compatible NVIDIA
GPU and driver. A CPU-only installation is also supported.

### 1. Install uv

If [uv](https://docs.astral.sh/uv/getting-started/installation/) is not installed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal so the installer’s PATH changes take effect, then check:

```bash
uv --version
```

### 2. Clone the repository

```bash
git clone --branch main https://github.com/Kharitok/Modulator_design.git
cd Modulator_design
```

Run the remaining commands from this cloned directory. No paths or Python
environments from the original developer’s machine are needed.

### 3. Create the environment and run a design

Choose either the GPU or CPU instructions below. Both create a local `.venv`
and install the versions recorded in `uv.lock`. Python **3.14.8** is pinned in
`.python-version`; uv [downloads Python if needed](https://docs.astral.sh/uv/guides/install-python/).
No Conda environment or manual activation is required. `uv run` selects the
project environment automatically, and `--locked` prevents changes to the
committed dependency resolution.

**NVIDIA GPU — Linux x86-64**

The default dependency group installs JAX with CUDA 13 runtime libraries.
The host needs a compatible NVIDIA GPU and driver **580 or newer**; see the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html).
The initial GPU dependency download is several gigabytes.

```bash
uv sync --locked

# Check the selected interpreter and available JAX devices.
uv run --locked python -c 'import sys, jax; print(sys.executable); print(jax.devices())'

# Run the example; the output directory is created automatically.
uv run --locked modulator-design --config example_config.json
```

The device list should contain `CudaDevice` entries for GPU execution. On a
cluster, run inside a GPU allocation. JAX uses the first visible GPU by default;
`CUDA_VISIBLE_DEVICES` can restrict which devices are visible.

**CPU only**

Skip the GPU dependencies and select the NumPy calculation backend:

```bash
uv sync --locked --no-group gpu

uv run --locked --no-group gpu modulator-design \
  --backend numpy --config example_config.json
```

**Keep `--no-group gpu` on every CPU-only `uv run` command**, including help,
tests, and report conversion. Omitting it enables the default GPU dependency
group again. CPU-only installation includes base JAX, but excludes CUDA plugins
and runtime packages.

## Where results are saved

If neither the command line nor the JSON configuration specifies an output
path, each run creates:

```text
results/run_YYYYMMDDTHHMMSSZ/
```

The timestamp uses **UTC with one-second resolution**. The path is relative to
your shell’s current working directory. Following the clone instructions above
therefore saves results under your own `Modulator_design/results/` directory.
The program creates `results/` and the run directory if they do not exist.

To choose another location:

```bash
uv run --locked modulator-design \
  --config example_config.json --output results/my_design
```

Absolute output paths are accepted too. Choose a new or empty directory:
existing nonempty directories are refused. Give simultaneous runs distinct
`--output` paths because default timestamps can coincide within the same second.

A successful run contains:

```text
results/run_YYYYMMDDTHHMMSSZ/
├── settings.json                 # Geometry and sampling settings
├── summary.json                  # Metrics and software/device information
├── initialization.json           # Feasibility-search diagnostics
├── traces.json                   # Sampling and order traces
├── sampling.npz                  # Final centers and production snapshots
├── reference_statistics.npz       # Diagnostic reference realizations
├── progress.log
├── sweep_summary.json            # Status, also written for a single target
├── chain_00/
│   ├── centers_um.csv             # Continuous hole centers in micrometers
│   ├── layout.svg                 # Exact circular-hole geometry
│   ├── design.npz                 # Phase amplitude and normalized Fourier data
│   ├── diagnostics.npz            # Spatial and spectral statistics
│   ├── pair_statistics.csv
│   ├── metrics.json
│   ├── optics.png
│   └── statistics.png
└── chain_01/, chain_02/, ...
```

Open the PNG figures to inspect the design, diffraction, and correlations.
CSV and SVG files contain the continuous geometry; `design.npz` contains its
raster representation. The default is three independent chains, with every
final layout retained.

Generated runs and reference reports are ignored by Git. A new clone has no
precomputed results and creates its own outputs. A design run does not
automatically create a Markdown or standalone HTML report.

## Change the design parameters

Edit [example_config.json](example_config.json), or pass command-line options.
Explicit options override the corresponding JSON settings.

| Parameter | Option | Default |
|---|---|---:|
| Square side | `--side-um` | 10 µm |
| Rectangular extent | `--width-um`, `--height-um` | Each uses the square side |
| Hole diameter | `--diameter-nm` | 300 nm |
| Hole radius, as an alternative | `--radius-nm` | Not specified |
| Minimum center spacing | `--separation-nm` | 450 nm |
| Raster pixel size | `--pixel-nm` | 10 nm |
| Hole area fraction | `--fill-fraction` | 0.30 |
| Explicit hole count, as an alternative | `--count` | Derived from area fraction |
| Random seed | `--seed` | 42 |

Use diameter **or** radius, and count **or** area fraction. The count is rounded
upward to meet a requested area fraction. Minimum center spacing must be at
least the hole diameter, every hole must fit inside the extent, and each extent
must be an integer multiple of the pixel size.

On the CLI, hole size, spacing, and pixels use **nanometers**; overall extents
use **micrometers**. The Python API uses micrometers for all lengths.

```bash
# A rectangle with an explicit count.
uv run --locked modulator-design \
  --width-um 12 --height-um 8 --radius-nm 150 --count 400 \
  --separation-nm 450 --pixel-nm 10 --output results/rectangle

# Compare hole area fractions.
uv run --locked modulator-design \
  --sweep-fill 0.25 0.30 0.32 0.35 --output results/density_sweep

# List all available options.
uv run --locked modulator-design --help
```

For CPU-only use, add `--no-group gpu` after `--locked` and `--backend numpy`
after `modulator-design`, as in the installation example.

Sweeps create an indexed subdirectory for each target and a combined
`density_comparison.png`. A failed target gets `failure.json` and no invalid
layout. A sweep continues after a feasibility-search failure; its exit code
is 0 if any target succeeds and 2 if all fail. Check `sweep_summary.json` for
the outcome of every target.

## How the modulator is designed

1. Determine the requested hole count and allowed center positions.
2. Generate independent random arrangements containing all centers. Initial
   arrangements may violate the spacing constraint; no lattice is used.
3. Relax short-range separation penalties with JAX, then polish candidates
   with a bounded CPU optimizer. Retain only valid arrangements. The NumPy
   backend skips JAX relaxation and uses the CPU optimizer directly.
4. Sample each valid arrangement with hard-core Monte Carlo: 95% local moves
   and 5% proposals to relocate a center anywhere in the allowed region.
   Reject proposals violating the walls or spacing. Movement size adapts
   during burn-in and stays fixed during production.
5. Rasterize each final layout and calculate diffraction and spatial statistics.
   The FFT evaluates the result; it does not guide placement or select a
   favorable final sample.

JAX accelerates batched relaxation and Fourier calculations on one device.
Numba compiles sequential Monte Carlo moves on CPU. One run is not distributed
across multiple GPUs.

The target distribution is uniform over valid continuous configurations at
fixed hole count. Finite runs do not certify equilibrium or globally optimal
randomness. Spacing, boundaries, and high density force correlations; dense
arrangements can become trapped or ordered. Search failure is not proof that
packing is impossible. Count and minimum spacing are not silently reduced.

| Sampling option | Default | Purpose |
|---|---:|---|
| `--init-attempts` | 12 | Potential independent starting arrangements |
| `--relax-steps` | 2,500 | JAX relaxation steps per arrangement |
| `--chains` | 3 | Valid independently initialized chains required |
| `--burn-sweeps` | 6,000 | Adaptive initial sampling |
| `--sample-sweeps` | 4,000 | Production sampling |
| `--snapshots` | 8 | Correlated production snapshots per chain |

One sweep means N proposed moves. Increase initialization attempts or relaxation
steps to investigate feasibility, and sampling sweeps to investigate mixing.
More computation does not guarantee either.

## Optical model and diagnostics

Vacuum holes have amplitude transmission **+1**, and solid material has
amplitude **−1**, representing a π phase shift with no absorption. Thus
`t = -1 + 2 * hole_mask` and `abs(t)**2 = 1` inside the aperture. The model
assumes uniform coherent illumination.

Saved optical power is the squared magnitude of a normalized `fft2` and sums
to one. Raw and mean-subtracted diffraction are both retained. `--pad-factor 2`
adds zeros outside the aperture to sample its Fourier transform more finely;
it does not increase real-space resolution. Frequencies are in cycles/µm.
Wavelength and propagation geometry are needed for conversion to angles or
detector coordinates.

Circular holes impose their own diffraction envelope. A separate continuous-
center structure factor isolates placement correlations from this form factor.
Further diagnostics include pair correlation `g(r)`, Ripley K/L, nearest-neighbor
distances, local/global sixfold order, angular spectrum harmonics, calibrated
window-count variance, and linear amplitude autocovariance.

Reference envelopes are descriptive, not formal confidence intervals. Snapshots
within a chain remain correlated. Low global order can coexist with locally
ordered domains. See [docs/design.md](docs/design.md) for the scientific design
and validation scope.

## Project structure

```text
Modulator_design/
├── pyproject.toml            # Dependencies, package metadata, CLI commands
├── uv.lock                   # Locked versions and hashes
├── .python-version           # Python 3.14.8
├── design_modulator.py       # Design CLI and density-sweep orchestration
├── build_html_report.py      # Optional Markdown-to-HTML report converter
├── example_config.json       # Editable reference settings
├── modulator/
│   ├── geometry.py           # Constraints, initialization, relaxation, sampling
│   ├── analysis.py           # Rasterization, Fourier and spatial statistics
│   └── report.py             # Data/layout exports, figures, and summaries
├── tests/                    # Unit/integration checks and saved-result audit
└── docs/                     # Scientific design and implementation notes
```

Installation creates `.venv/`; designs create `results/`; application caches
use `.cache/`. These directories are ignored by Git. Share the source and
`uv.lock` rather than copying an environment from another machine. The original
scripts also work with `uv run --locked python`.

## Verify an installation

```bash
uv run --locked python -B -m unittest discover -s tests -v
```

CPU-only version:

```bash
uv run --locked --no-group gpu python -B -m unittest discover -s tests -v
```

After generating at least one successful design, independently audit the saved
geometry and Fourier data:

```bash
uv run --locked python -B tests/validate_saved_results.py results
```

Add `--no-group gpu` for this command too if using the CPU-only environment.

The optional `modulator-report` command converts an **existing** Markdown
report and its referenced assets into standalone HTML. A source report must
be supplied; historical reports are not included in the repository. Run
`uv run --locked modulator-report --help` for its options.
