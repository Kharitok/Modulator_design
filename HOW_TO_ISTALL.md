1. Install uv

     On Linux, use the official installer (https://docs.astral.sh/uv/getting-started/installation/):

     curl -LsSf https://astral.sh/uv/install.sh | sh

     Open a new terminal, then check:

     uv --version

  2. Download the repository

     git clone --branch main https://github.com/Kharitok/Modulator_design.git
     cd Modulator_design

  3. Create the environment

     For an NVIDIA GPU machine:

     uv sync --locked

     This creates .venv and installs the versions recorded in uv.lock. uv also downloads the pinned
     Python version if needed. No Conda environment or manual activation is required. uv Python
     management (https://docs.astral.sh/uv/guides/install-python/), environment synchronization
     (https://docs.astral.sh/uv/concepts/projects/sync/).

     The GPU setup requires Linux x86-64, a compatible NVIDIA GPU, and driver 580 or newer. CUDA
     libraries are installed as dependencies. JAX requirements
     (https://docs.jax.dev/en/latest/installation.html).

     For CPU only, use this instead:

     uv sync --locked --no-group gpu

  4. Run the example design

     GPU version:

     uv run --locked modulator-design \
       --config example_config.json \
       --output results/first_run

     CPU version:

     uv run --locked --no-group gpu modulator-design \
       --backend numpy \
       --config example_config.json \
       --output results/first_cpu_run

     The example requests a 10 × 10 µm square, 300 nm holes, 450 nm minimum center spacing, and
     approximately 30% hole coverage.

     Results include coordinates, SVG layouts, phase masks, diffraction plots, and correlation
     statistics. Choose a fresh output directory for every run.

  5. Change parameters or check the installation

     Edit example_config.json, or inspect the available options:

     uv run --locked modulator-design --help

     Run the tests:

     uv run --locked python -B -m unittest discover -s tests -v

     CPU-only users should include --no-group gpu on every uv run command.