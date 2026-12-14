"""Exercise actual CLI outputs, including a failure instead of a partial layout."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_end_to_end_writes_geometry_and_unit_power_optics(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, "-B", str(ROOT / "design_modulator.py"),
                       "--config", str(ROOT / "example_config.json"),
                       "--count", "8", "--side-um", "2", "--diameter-nm", "150",
                       "--separation-nm", "300", "--pixel-nm", "20",
                       "--chains", "1", "--burn-sweeps", "10", "--sample-sweeps", "10",
                       "--snapshots", "2", "--init-attempts", "2", "--relax-steps", "0",
                       "--backend", "numpy", "--output", directory]
            result = subprocess.run(command, text=True, capture_output=True, cwd=ROOT)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads((Path(directory)/"summary.json").read_text())
            self.assertEqual(summary["geometry"]["count"], 8)
            with np.load(Path(directory)/"chain_00"/"design.npz") as data:
                self.assertEqual(data["centers_um"].shape, (8, 2))
                self.assertEqual(data["transfer"].shape, (100, 100))
                self.assertAlmostEqual(float(data["power"].sum()), 1., places=8)
            self.assertTrue((Path(directory)/"chain_00"/"layout.svg").is_file())

    def test_invalid_input_returns_error_without_a_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-B", str(ROOT/"design_modulator.py"),
                                     "--count", "4", "--separation-nm", "100",
                                     "--output", directory], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((Path(directory)/"chain_00"/"layout.svg").exists())

    def test_sweep_targets_with_same_count_keep_separate_results(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", str(ROOT/"design_modulator.py"),
                 "--sweep-fill", "0.0300", "0.0301", "--side-um", "2",
                 "--diameter-nm", "150", "--separation-nm", "300", "--pixel-nm", "20",
                 "--chains", "1", "--burn-sweeps", "2", "--sample-sweeps", "2",
                 "--snapshots", "1", "--init-attempts", "1", "--relax-steps", "0",
                 "--backend", "numpy", "--references", "2", "--output", directory],
                capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            runs = json.loads((Path(directory)/"sweep_summary.json").read_text())["runs"]
            self.assertEqual(runs[0]["summary"]["geometry"]["count"], 7)
            self.assertEqual(runs[1]["summary"]["geometry"]["count"], 7)
            self.assertNotEqual(runs[0]["directory"], runs[1]["directory"])


if __name__ == "__main__":
    unittest.main()
