# Modulator implementation plan

**Goal:** reusable constrained-random hole design and honest diffraction diagnostics.
**Spec:** `docs/design.md`.
**Architecture:** geometry/sampling, analysis, and a CLI/report layer. NumPy,
SciPy, Matplotlib, Numba, and JAX, now managed in the project-local uv environment.
Tests use standard-library unittest.

**Historical context:** the initial implementation started in an empty directory
without a Git repository and used the supplied SPI_VAE environment. The project
now has a Git repository and a dedicated uv environment; see `README.md` for
current setup and execution commands. The checklist below records the completed
initial implementation.

1. [x] Write scientific regression tests in `tests/test_modulator.py` for
   `Geometry`, `generate_designs`, `rasterize`, `diffraction`, and
   `point_statistics`. Run unittest and observe missing implementation.
2. [x] Implement `modulator/geometry.py`: validate units/grid and configuration;
   derive integer count using ceiling for target coverage; conservative packing
   exclusion bound; random-start batch soft-overlap relaxation and polishing;
   strict final geometry check; compiled hard-core MCMC; diagnostic traces.
3. [x] Implement `modulator/analysis.py`: exact raster, normalized FFT with JAX
   batch option and NumPy fallback, padded finite-aperture autocovariance,
   continuous centered structure factor, rectangular edge-corrected g/K,
   nearest neighbors, sixfold order, window counts, angular peak diagnostics.
4. [x] Implement `design_modulator.py` and `modulator/report.py`: flexible CLI,
   seed-separated chains and references, saved arrays/CSV/SVG/plots/JSON,
   robust density sweep statuses, comparison figure. Add `example_config.json`.
5. [x] Run tests and a small end-to-end smoke test; inspect outputs and fix
   scientifically meaningful failures before expensive runs.
6. [x] Run the 10 um / 300 nm / 450 nm / 10 nm reference at several densities
   including 30%, with independent chains and bounded high-density searches.
   Check every saved layout independently; inspect plots and mixing evidence.
7. [x] Write `README.md` and generated results discussion with exact commands,
   metrics and limitations, alternative diagnostics and primary references.
   Run final tests and output validation; review source and artifacts.
