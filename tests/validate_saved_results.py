"""Independent artifact audit; run with the supplied environment's python -B.

Reads saved CSV/SVG/NumPy files and uses pdist and NumPy FFT, independently
of the sampler's linked cells, cKDTree validator, and JAX transforms.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.distance import pdist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1]/"results")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    checked = []
    for path in sorted(args.root.rglob("summary.json")):
        summary = json.loads(path.read_text())
        if summary.get("status") != "success" or "geometry" not in summary:
            continue
        g = summary["geometry"]
        for chain in summary["chains"]:
            directory = path.parent/f"chain_{chain['chain']:02d}"
            centers = np.loadtxt(directory/"centers_um.csv", delimiter=",", skiprows=1).reshape(-1, 2)
            assert centers.shape == (g["count"], 2), directory
            lo, hi = g["diameter_um"]/2, np.array([g["width_um"], g["height_um"]])-g["diameter_um"]/2
            assert np.all(centers >= lo-1e-10) and np.all(centers <= hi+1e-10), directory
            minimum = float(pdist(centers).min()) if len(centers) > 1 else None
            assert minimum is None or minimum >= g["separation_um"]-1e-10, directory
            svg = ET.parse(directory/"layout.svg").getroot()
            circles = svg.findall("{http://www.w3.org/2000/svg}circle")
            assert len(circles) == g["count"], directory
            for circle, (x, y) in zip(circles, centers):
                np.testing.assert_allclose([float(circle.attrib["cx"]), float(circle.attrib["cy"]),
                                            float(circle.attrib["r"])],
                                           [x, g["height_um"]-y, g["diameter_um"]/2], atol=1e-9, rtol=1e-10)
            with np.load(directory/"design.npz") as data:
                np.testing.assert_array_equal(data["centers_um"], centers)
                t, power = data["transfer"], data["power"]
                assert t.shape == tuple(g["shape_yx"]), directory
                assert np.all((t == 1) | (t == -1)), directory
                denominator = np.sqrt(t.size*power.size)
                amplitude = np.fft.fftshift(np.fft.fft2(t, s=power.shape))/denominator
                np.testing.assert_allclose(power, abs(amplitude)**2, rtol=2e-8, atol=1e-13)
                np.testing.assert_allclose(data["amplitude"], amplitude, rtol=2e-5, atol=1e-8)
                assert abs(float(power.sum())-1) < 1e-9, directory
                residual_power = 1-float(np.mean(t))**2
                assert abs(float(data["fluctuation_power"].sum())-residual_power) < 1e-9, directory
                pixel_fraction = float(np.mean(t == 1))
            with np.load(directory/"diagnostics.npz") as data:
                # Bins wholly inside the excluded radius must be empty.
                inside = data["r_edges_um"][1:] < g["separation_um"]
                assert np.all(data["g_r"][inside] == 0), directory
                zero = len(data["frequency_per_um"])//2
                assert abs(float(data["S_connected"][zero, zero])) < 1e-12, directory
            with np.load(path.parent/"reference_statistics.npz") as references:
                # Corrected count-window references must actually be stored.
                assert references["fano_independent_centers"].shape[0] >= 1
            checked.append({"directory": str(directory), "holes": len(centers),
                            "minimum_spacing_nm": None if minimum is None else minimum*1000,
                            "pixel_hole_fraction": pixel_fraction, "power_sum": float(power.sum())})
            print(f"PASS {directory}: N={len(centers)}, min spacing={minimum}, power=1", flush=True)
    assert checked, "No successful saved results found"
    for path in sorted(args.root.rglob("failure.json")):
        assert not list(path.parent.glob("chain_*/layout.svg")), path
    if args.save:
        args.save.write_text(json.dumps({"checked_designs": len(checked), "checks": checked}, indent=2)+"\n")
    print(f"Validated {len(checked)} saved designs independently.")


if __name__ == "__main__":
    main()
