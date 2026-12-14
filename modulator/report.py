"""Save reusable design artifacts and inspectable scientific diagnostics."""
import json
import platform
import sys
from pathlib import Path
import importlib.metadata
import hashlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from .analysis import (rasterize, diffraction, point_statistics, structure_factor,
                       autocovariance, window_variance, spectral_diagnostics, radial_average)
from .geometry import validate_centers


def write_json(path, content):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(f"Cannot serialize {type(x)}")
    Path(path).write_text(json.dumps(content, indent=2, default=convert, allow_nan=False) + "\n")


def software_info(backend):
    versions = {p: importlib.metadata.version(p) for p in ("numpy", "scipy", "matplotlib", "numba")}
    result = {"python": sys.version, "executable": sys.executable,
              "platform": platform.platform(), "packages": versions, "backend": backend}
    root = Path(__file__).resolve().parents[1]
    sources = [root/"design_modulator.py", *sorted((root/"modulator").glob("*.py"))]
    result["source_sha256"] = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in sources}
    if backend == "jax":
        import jax
        versions["jax"] = jax.__version__
        result["jax_devices"] = [str(d) for d in jax.devices()]
        result["jax_default_device"] = str(jax.devices()[0])
        result["jax_x64"] = bool(jax.config.jax_enable_x64)
    return result


def save_svg(path, centers, g):
    # SVG supports mm, not um: convert physical extent while keeping um viewBox.
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{g.width_um/1000:.12g}mm" '
             f'height="{g.height_um/1000:.12g}mm" viewBox="0 0 {g.width_um:.12g} {g.height_um:.12g}">',
             '<title>Circular holes: white vacuum, black pi-phase solid; viewBox units are micrometers</title>',
             f'<rect width="{g.width_um:.12g}" height="{g.height_um:.12g}" fill="black"/>']
    for x, y in centers:
        lines.append(f'<circle cx="{x:.12g}" cy="{g.height_um-y:.12g}" r="{g.diameter_um/2:.12g}" fill="white"/>')
    lines.append('</svg>')
    Path(path).write_text("\n".join(lines) + "\n")


def _image(axis, data, extent, title, cmap="viridis", **kwargs):
    artist = axis.imshow(data, origin="lower", extent=extent, cmap=cmap, **kwargs)
    axis.set_title(title, fontsize=10)
    axis.set_aspect("equal")
    return artist


def _plots(directory, g, t, optical, sf, stats, covariance, counts, trace, reference, hard_envelope):
    extent = [0, g.width_um, 0, g.height_um]
    fx, fy = optical["fx_per_um"], optical["fy_per_um"]
    fextent = [fx[0], fx[-1], fy[0], fy[-1]]
    freq = sf["frequency_per_um"]
    sfextent = [freq[0], freq[-1], freq[0], freq[-1]]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    _image(axes[0, 0], t, extent, f"Phase amplitude: {g.count} holes, {g.actual_fill_fraction:.2%} area",
           cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
    axes[0, 0].set(xlabel="x (um)", ylabel="y (um)")
    for ax, power, title in ((axes[0, 1], optical["power"], "|fft2(t)|² / normalization"),
                              (axes[0, 2], optical["fluctuation_power"], "Mean-subtracted diffraction")):
        im = _image(ax, np.log10(np.maximum(power, 1e-12)), fextent, title,
                    vmin=-8, vmax=-2.5, interpolation="nearest")
        limit = min(6., float(fx.max()), float(fy.max()))
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="fx (cycles/um)", ylabel="fy (cycles/um)")
        fig.colorbar(im, ax=ax, label="log10(power / incident power)", shrink=0.8)
    im = _image(axes[1, 0], sf["S_normalized"], sfextent, "Centers only: finite-window corrected S(f)",
                norm=LogNorm(vmin=0.01, vmax=100), interpolation="nearest")
    axes[1, 0].set(xlabel="fx (cycles/um)", ylabel="fy (cycles/um)")
    fig.colorbar(im, ax=axes[1, 0], label="S, independent-center baseline = 1", shrink=0.8)
    radius_edges = np.linspace(0, min(12., float(fx.max()), float(fy.max())), 160)
    radial = radial_average(optical["fluctuation_power"], fx, fy, radius_edges)
    axes[1, 1].semilogy((radius_edges[:-1]+radius_edges[1:])/2, radial)
    axes[1, 1].axvline(1.21967/g.diameter_um, color="gray", ls=":", label="single-hole first zero")
    axes[1, 1].set(xlabel="radial frequency (cycles/um)", ylabel="mean power per FFT pixel",
                   title="Hole form factor remains in optical FFT",
                   ylim=(max(float(np.nanmax(radial))*1e-7, 1e-18), float(np.nanmax(radial))*3))
    axes[1, 1].legend(fontsize=8)
    c = covariance
    im = _image(axes[1, 2], c["covariance"],
                [c["dx_um"][0], c["dx_um"][-1], c["dy_um"][0], c["dy_um"][-1]],
                "Linear amplitude autocovariance C / C(0)", cmap="RdBu_r", vmin=-0.2, vmax=0.2)
    limit = min(2., g.width_um/2, g.height_um/2)
    axes[1, 2].set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="lag x (um)", ylabel="lag y (um)")
    fig.colorbar(im, ax=axes[1, 2], shrink=0.8)
    fig.savefig(directory/"optics.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    r = stats["r_um"]
    ax = axes[0, 0]
    ax.fill_between(r, hard_envelope[0], hard_envelope[1], color="C0", alpha=.18,
                    label="hard-core snapshots: 10–90% (correlated)")
    ax.fill_between(r, reference["g_low"], reference["g_high"], color="gray", alpha=.22,
                    label="independent centers: 10–90%")
    ax.plot(r, stats["g_r"], label="this configuration")
    ax.axhline(1, color="k", ls=":")
    ax.axvline(g.separation_um, color="r", ls=":", label="minimum center spacing")
    ax.set(xlabel="separation r (um)", ylabel="g(r)", title="Translation-corrected pair correlation")
    ax.legend(fontsize=7)
    ax = axes[0, 1]
    ax.plot(stats["r_edges_um"][1:], stats["L_minus_r_um"])
    ax.fill_between(stats["r_edges_um"][1:], reference["L_low"], reference["L_high"], color="gray", alpha=.22)
    ax.axhline(0, color="k", ls=":")
    ax.set(xlabel="r (um)", ylabel="sqrt(K/pi) − r (um)", title="Ripley L: independent-center baseline 0")
    ax = axes[0, 2]
    if len(stats["nearest_um"]):
        ax.hist(stats["nearest_um"]*1000, bins=22, density=True, alpha=.7)
    ax.axvline(g.separation_um*1000, color="r", ls=":")
    ax.set(xlabel="nearest center distance (nm)", ylabel="probability density (1/nm)", title="Nearest neighbors (boundary affected)")
    ax = axes[1, 0]
    ax.plot(counts["window_side_um"], counts["fano_factor"], "o-", label="design")
    ax.plot(counts["window_side_um"], reference["fano_mean"], "--", label="independent centers: same estimator")
    ax.fill_between(counts["window_side_um"], reference["fano_low"], reference["fano_high"],
                    color="gray", alpha=.22, label="independent centers: 10–90%")
    ax.set(xlabel="square counting-window side (um)", ylabel="variance(count) / mean(count)",
           title="Scale-dependent number fluctuations")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    sweeps = [x["sweep"] for x in trace]
    ax.plot(sweeps, [x["psi6_global"] for x in trace], label="|mean psi6|: global")
    ax.plot(sweeps, [x["psi6_local"] for x in trace], label="mean |psi6|: local")
    production = [x["sweep"] for x in trace if x["phase"] == "burn"]
    if production:
        ax.axvline(max(production), color="k", ls=":", label="burn-in ends")
    ax.set(xlabel="Monte Carlo sweeps", ylabel="sixfold bond order", ylim=(0, 1), title="Six-nearest-neighbor angular order")
    ax.legend(fontsize=8)
    ax = axes[1, 2]
    ax.plot(sweeps, [x["msd_um2"] for x in trace], color="C2")
    ax.set(xlabel="Monte Carlo sweeps", ylabel="mean squared displacement (um²)", title="Motion from random relaxed initialization")
    other = ax.twinx()
    other.plot(sweeps, [np.nan if x["acceptance"] is None else x["acceptance"] for x in trace], color="C1", alpha=.5)
    other.set(ylabel="move acceptance", ylim=(0, 1))
    fig.savefig(directory/"statistics.png", dpi=170)
    plt.close(fig)


def save_design_batch(output, g, batch, settings, backend="jax", pad_factor=1, references=24, log=print):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"settings.json", {"geometry": g.to_dict(), "sampling": settings,
                                       "fft_pad_factor": pad_factor, "backend": backend})
    write_json(output/"traces.json", batch.traces)
    write_json(output/"initialization.json", batch.initialization)
    np.savez_compressed(output/"sampling.npz", centers_um=batch.centers, snapshots_um=batch.snapshots)
    log("Rasterizing and transforming independent-chain designs")
    transfer = rasterize(batch.centers, g)
    optical = diffraction(transfer, g.pixel_um, pad_factor=pad_factor, backend=backend)
    hard_stats = [point_statistics(p, g) for p in batch.snapshots.reshape(-1, g.count, 2)]
    hard_g = np.stack([s["g_r"] for s in hard_stats])
    if g.count > 1:
        hard_envelope = np.quantile(hard_g, [.1, .9], axis=0)
    else:
        hard_envelope = np.zeros((2, hard_g.shape[-1]))
    reference_rng = np.random.default_rng(np.random.SeedSequence([settings["seed"], 98317]))
    uniform_stats = [point_statistics(reference_rng.random((g.count, 2))*g.center_span_um + g.diameter_um/2, g)
                     for _ in range(references)]
    uniform_g = np.stack([s["g_r"] for s in uniform_stats])
    uniform_l = np.stack([s["L_minus_r_um"] for s in uniform_stats])
    reference = {"g_low": np.quantile(uniform_g, .1, axis=0), "g_high": np.quantile(uniform_g, .9, axis=0),
                 "L_low": np.quantile(uniform_l, .1, axis=0), "L_high": np.quantile(uniform_l, .9, axis=0)}
    count_reference = window_variance(batch.centers[0], g, seed=settings["seed"]+2718,
                                      reference_realizations=references)
    reference.update(fano_mean=count_reference["reference_fano_mean"],
                     fano_low=count_reference["reference_fano_low"],
                     fano_high=count_reference["reference_fano_high"])
    np.savez_compressed(output/"reference_statistics.npz", g_hard_snapshots=hard_g,
                        g_independent_centers=uniform_g, L_independent_centers=uniform_l,
                        fano_independent_centers=count_reference["reference_fano_realizations"],
                        r_um=hard_stats[0]["r_um"], hard_envelope=hard_envelope, **reference)
    summaries = []
    for i, centers in enumerate(batch.centers):
        directory = output/f"chain_{i:02d}"
        directory.mkdir(exist_ok=True)
        np.savetxt(directory/"centers_um.csv", centers, delimiter=",", header="x_um,y_um", comments="")
        save_svg(directory/"layout.svg", centers, g)
        stats = point_statistics(centers, g)
        sf = structure_factor(centers, g, backend=backend)
        counts = window_variance(centers, g, seed=settings["seed"] + i + 2718)
        cov = autocovariance(transfer[i], g.pixel_um)
        spectrum = spectral_diagnostics(sf, g)
        opt = {key: value[i] if key in ("amplitude", "power", "fluctuation_power", "dc_power") else value
               for key, value in optical.items()}
        # Store full precision power for verification; complex64 amplitude is
        # sufficient to reconstruct the displayed phase at raster resolution.
        np.savez_compressed(directory/"design.npz", centers_um=centers, transfer=transfer[i],
                            amplitude=opt["amplitude"].astype(np.complex64), power=opt["power"],
                            fluctuation_power=opt["fluctuation_power"], fx_per_um=opt["fx_per_um"],
                            fy_per_um=opt["fy_per_um"], pixel_um=g.pixel_um)
        np.savez_compressed(directory/"diagnostics.npz", **{k: v for k, v in stats.items() if isinstance(v, np.ndarray)},
                            **sf, **counts, covariance=cov["covariance"].astype(np.float32),
                            lag_x_um=cov["dx_um"], lag_y_um=cov["dy_um"])
        np.savetxt(directory/"pair_statistics.csv",
                   np.column_stack((stats["r_um"], stats["g_r"], stats["r_edges_um"][1:],
                                    stats["K_um2"], stats["L_minus_r_um"])), delimiter=",",
                   header="r_mid_um,g_r,r_upper_um,K_um2,L_minus_r_um", comments="")
        validation = validate_centers(centers, g)
        summary = {"chain": i, **validation, "hole_fraction_continuous": g.actual_fill_fraction,
                   "hole_fraction_pixels": float(np.mean(transfer[i] == 1)),
                   "fft_total_power": float(opt["power"].sum()),
                   "fluctuation_power_total": float(opt["fluctuation_power"].sum()),
                   "dc_pixel_power": float(opt["dc_power"]),
                   "unpad_forward_mode_fraction": float(np.mean(transfer[i])**2),
                   "psi6_global": stats["psi6_global"], "psi6_local": stats["psi6_local"],
                   "production_acceptance_mean": float(np.mean([x["acceptance"] for x in batch.traces[i] if x["phase"] == "sample"])),
                   "final_msd_um2": batch.traces[i][-1]["msd_um2"],
                   **{k: v for k, v in spectrum.items() if not isinstance(v, np.ndarray)}}
        write_json(directory/"metrics.json", summary)
        _plots(directory, g, transfer[i], opt, sf, stats, cov, counts, batch.traces[i], reference, hard_envelope)
        summaries.append(summary)
        log(f"saved {directory.name}: spacing >= {validation['minimum_center_distance_um']}, total FFT power={opt['power'].sum():.10f}")
    summary = {"status": "success", "status_meaning": "Geometry valid; randomness and equilibration are not certified.",
               "geometry": g.to_dict(), "sampling": settings,
               "software": software_info(backend), "chains": summaries,
               "reference": {"independent_uniform_realizations": references,
                             "hard_core_independent_chains": len(batch.centers),
                             "hard_core_snapshots_per_chain": batch.snapshots.shape[1],
                             "envelope": "descriptive 10–90%; within-chain snapshots are correlated",
                             "independent_centers": "fixed N; may overlap; not a feasible optical layout"},
               "limitations": ["Finite Monte Carlo sampling does not guarantee equilibrium or maximum randomness.",
                               "Exclusion, walls and high density impose correlations.",
                               "Individual speckle peaks alone are not evidence of crystalline order.",
                               "No scattering angles or detector distances without wavelength/energy and propagation geometry.",
                               "Assumes ideal pi phase, unit amplitude, uniform coherent illumination; neglects absorption.",
                               "FFT has zero padding as specified; the image itself is not periodically tiled."]}
    write_json(output/"summary.json", summary)
    return summary


def density_comparison(output, runs):
    output = Path(output)
    successful = [r for r in runs if r["status"] == "success"]
    if not successful:
        return
    fig, axes = plt.subplots(len(successful), 4, figsize=(16, 3.8*len(successful)),
                             squeeze=False, constrained_layout=True)
    for row, run in enumerate(successful):
        path = Path(run["directory"])
        g = run["summary"]["geometry"]
        with np.load(path/"chain_00"/"design.npz") as data:
            _image(axes[row, 0], data["transfer"], [0, g["width_um"], 0, g["height_um"]],
                   f"{g['actual_fill_fraction']:.2%} holes; N={g['count']}", cmap="gray", vmin=-1, vmax=1)
            fx, fy = data["fx_per_um"], data["fy_per_um"]
            _image(axes[row, 1], np.log10(np.maximum(data["fluctuation_power"], 1e-12)),
                   [fx[0], fx[-1], fy[0], fy[-1]], "log10 mean-subtracted diffraction", vmin=-8, vmax=-2.5)
            limit = min(6., float(fx.max()), float(fy.max()))
            axes[row, 1].set(xlim=(-limit, limit), ylim=(-limit, limit))
        with np.load(path/"chain_00"/"diagnostics.npz") as data:
            f = data["frequency_per_um"]
            _image(axes[row, 2], data["S_normalized"], [f[0], f[-1], f[0], f[-1]],
                   "Centers only: corrected S(f)", norm=LogNorm(.01, 100))
        for chain in run["summary"]["chains"]:
            with np.load(path/f"chain_{chain['chain']:02d}"/"diagnostics.npz") as data:
                axes[row, 3].plot(data["r_um"], data["g_r"], alpha=.75, lw=1,
                                  label=f"chain {chain['chain']}; |psi6|={chain['psi6_global']:.2f}")
        axes[row, 3].axhline(1, color="k", ls=":")
        axes[row, 3].set(title="Pair correlation: independent chains", xlabel="separation (um)", ylabel="g(r)")
        axes[row, 3].legend(fontsize=7)
        axes[row, 0].set(xlabel="x (um)", ylabel="y (um)")
        for col in (1, 2):
            axes[row, col].set(xlabel="fx (cycles/um)", ylabel="fy (cycles/um)")
    fig.savefig(output/"density_comparison.png", dpi=170)
    plt.close(fig)
