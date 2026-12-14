# Random circular-hole X-ray phase modulator

Approved scientific requirements: a configurable rectangular extent (square by
default), circular holes wholly inside the extent, diameter/radius, count or
target hole area fraction, minimum center separation, pixel size, and seed.
Reference geometry: 10 x 10 um, diameter 300 nm, center separation 450 nm,
10 nm pixels. Seek 30--40% hole coverage without introducing lattice peaks.
All source and results live here. Run with the project-local Python 3.14 uv
environment using `uv run --locked`. The original SPI_VAE/.venv was used for
the historical reference results and must not be modified.

## Sampling and feasibility

The target is the maximum entropy distribution over configurations at fixed
count subject to hard separation and wall constraints, relative to Lebesgue
measure on center coordinates. This is a modeling choice, not a guarantee
that any finite Monte Carlo run is fully mixed or correlation-free. Hard
exclusion and dense packing force correlations. Do not optimize a single FFT
to be flat: this can suppress fluctuations and introduce extra correlations.

Create independent uniform random starts, relax their soft overlaps in a
JAX-vectorized batch, and polish with bounded minimization. Accept only
geometrically valid results. Never initialize a lattice. Use hard-core
Metropolis moves (symmetric local displacement mixed with global relocation),
adaptive step size only in burn-in, and fixed step size in production. Numba
compiles the sequential accept/reject moves on CPU; JAX handles batched
relaxation and batched image FFTs. Persist initialization residuals, acceptance,
order and displacement traces. Search failure is not proof of infeasibility.

## Optical and statistical analysis

Rasterize at pixel centers: t=+1 in vacuum holes, t=-1 in solid (pi phase,
unit amplitude). Outside the finite rectangle is zero when zero padding.
The design is pure phase: |t|^2=1 everywhere inside the aperture. Store
continuous coordinates independently of rasterization. Normalize FFT power
so it sums to one by Parseval, including padding. Save raw and mean-subtracted
diffraction and finite-aperture-corrected continuous center structure factor.
Analyze 2D peaks, angular anisotropy, radial spectra, pair correlation and
Ripley K with rectangular translation edge correction, nearest neighbors,
sixfold bond order, and scale-dependent window count variance. No image
entropy or single flatness score is treated as proof of randomness.

Use independent hard-core chains as the appropriate constrained reference;
fixed-count independent uniform centers (which may overlap) provide a labeled
unconstrained mathematical reference only. Envelopes are descriptive, not
formal hypothesis-test confidence bands. Correlated snapshots are never
counted as independent realizations. Report finite-size and mixing limits.

## Deliverables and validation

Python API and command line, JSON configuration, density sweep, exact vector
SVG layout, center CSV, compressed NumPy arrays, diagnostic figures, summaries,
and README with examples and interpretation. Verify count, containment,
separation, raster signs and area, FFT Parseval/DC/conjugate symmetry,
edge-corrected independent-point statistics, reproducible seeded sampling,
failure behavior, and a small end-to-end run before full-resolution runs.
