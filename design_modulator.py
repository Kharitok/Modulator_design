#!/usr/bin/env python3
"""Configurable random circular-hole phase modulator; see README.md."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

from modulator.geometry import Geometry, PackingError, generate_designs
from modulator.report import save_design_batch, density_comparison, write_json


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--config", type=Path, help="JSON with CLI argument names using underscores")
    p.add_argument("--side-um", type=float, default=10., help="square side; width/height individually override")
    p.add_argument("--width-um", type=float)
    p.add_argument("--height-um", type=float)
    size = p.add_mutually_exclusive_group()
    size.add_argument("--diameter-nm", type=float, default=300.)
    size.add_argument("--radius-nm", type=float)
    amount = p.add_mutually_exclusive_group()
    amount.add_argument("--count", type=int)
    amount.add_argument("--fill-fraction", type=float, help="area fraction, e.g. 0.30; rounds count UP")
    amount.add_argument("--sweep-fill", type=float, nargs="+", help="run independent designs at these area fractions")
    p.add_argument("--separation-nm", type=float, default=450., help="minimum CENTER-to-CENTER distance")
    p.add_argument("--pixel-nm", type=float, default=10.)
    p.add_argument("--chains", type=int, default=3, help="independent random starts")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--burn-sweeps", type=int, default=6000)
    p.add_argument("--sample-sweeps", type=int, default=4000)
    p.add_argument("--snapshots", type=int, default=8, help="correlated production snapshots PER chain")
    p.add_argument("--relax-steps", type=int, default=2500, help="batched JAX soft-overlap steps")
    p.add_argument("--init-attempts", type=int, default=12, help="bounded number of random-start attempts")
    p.add_argument("--backend", choices=("jax", "numpy"), default="jax", help="initialization and FFT backend; MCMC uses Numba CPU")
    p.add_argument("--pad-factor", type=int, default=1, help="zero padding factor for optical FFT")
    p.add_argument("--references", type=int, default=24, help="independent fixed-N uniform-center diagnostic references")
    p.add_argument("--output", type=Path, default=Path("results")/datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ"))
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = parser()
    prelim, _ = p.parse_known_args(argv)
    if prelim.config:
        config = json.loads(prelim.config.read_text())
        allowed = {a.dest for a in p._actions} - {"help", "config"}
        unknown = set(config) - allowed
        if unknown:
            p.error(f"Unknown configuration keys: {sorted(unknown)}")
        if "output" in config:
            config["output"] = Path(config["output"])
        # An explicit option replaces the whole mutually exclusive group in
        # JSON, just as it does on the command line without a config file.
        for group in (("count", "fill_fraction", "sweep_fill"), ("diameter_nm", "radius_nm")):
            if any(any(token == "--" + name.replace("_", "-") or
                           token.startswith("--" + name.replace("_", "-") + "=")
                       for token in argv) for name in group):
                for name in group:
                    config.pop(name, None)
        if config.get("diameter_nm") is not None and config.get("radius_nm") is not None:
            p.error("Specify diameter_nm OR radius_nm in configuration")
        p.set_defaults(**config)
    args = p.parse_args(argv)
    # argparse mutual exclusion does not apply to defaults loaded from JSON.
    if sum(value is not None for value in (args.count, args.fill_fraction, args.sweep_fill)) > 1:
        p.error("Specify only one of count, fill_fraction, sweep_fill")
    if args.references < 1:
        p.error("references must be positive")
    if args.pad_factor < 1:
        p.error("pad-factor must be positive")
    if args.seed < 0:
        p.error("seed must be nonnegative")
    if args.output.exists() and any(args.output.iterdir()):
        p.error(f"Output directory is not empty: {args.output}; choose a new directory")
    base = dict(width_um=args.width_um if args.width_um is not None else args.side_um,
                height_um=args.height_um if args.height_um is not None else args.side_um,
                diameter_um=(2*args.radius_nm if args.radius_nm is not None else args.diameter_nm)/1000,
                separation_um=args.separation_nm/1000, pixel_um=args.pixel_nm/1000)
    fractions = args.sweep_fill or [args.fill_fraction if args.fill_fraction is not None else (None if args.count is not None else .30)]
    # Validate all geometries before any numerical work or output creation.
    try:
        geometries = [Geometry(**base, count=args.count, fill_fraction=f) for f in fractions]
    except ValueError as exc:
        p.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    runs = []
    started = time.perf_counter()
    with (args.output/"progress.log").open("w", buffering=1) as logfile:
        def log(message):
            print(message, flush=True)
            logfile.write(message + "\n")
        for index, g in enumerate(geometries):
            name = f"{index:02d}_fill_{100*g.actual_fill_fraction:05.2f}_N{g.count}".replace(".", "p")
            directory = args.output/name if args.sweep_fill else args.output
            settings = dict(chains=args.chains, seed=args.seed + index*100003,
                            burn_sweeps=args.burn_sweeps, sample_sweeps=args.sample_sweeps,
                            snapshots=args.snapshots, relax_steps=args.relax_steps,
                            init_attempts=args.init_attempts, use_jax=args.backend == "jax")
            log(f"Design {index+1}/{len(geometries)}: N={g.count}, holes={g.actual_fill_fraction:.4%}, {g.width_um} x {g.height_um} um")
            then = time.perf_counter()
            try:
                batch = generate_designs(g, log=log, **settings)
                summary = save_design_batch(directory, g, batch, settings, backend=args.backend,
                                            pad_factor=args.pad_factor, references=args.references, log=log)
                run = {"status": "success", "directory": str(directory.resolve()), "summary": summary}
            except PackingError as exc:
                directory.mkdir(exist_ok=True, parents=True)
                failure = {"status": "search_failed", "geometry": g.to_dict(), "sampling": settings, "reason": str(exc)}
                write_json(directory/"failure.json", failure)
                log(str(exc))
                run = {**failure, "directory": str(directory.resolve())}
            run["elapsed_seconds"] = time.perf_counter() - then
            runs.append(run)
            write_json(args.output/"sweep_summary.json", {"runs": runs, "elapsed_seconds": time.perf_counter()-started})
        if args.sweep_fill:
            density_comparison(args.output, runs)
        successes = sum(r["status"] == "success" for r in runs)
        log(f"Finished: {successes}/{len(runs)} densities found, elapsed {time.perf_counter()-started:.1f} s")
    return 0 if any(r["status"] == "success" for r in runs) else 2


if __name__ == "__main__":
    sys.exit(main())
