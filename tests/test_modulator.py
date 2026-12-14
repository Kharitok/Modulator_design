"""Scientific contracts: tests catch real geometry, optics, and estimator errors."""
import unittest
import numpy as np

from modulator.geometry import Geometry, generate_designs, validate_centers
from modulator.analysis import rasterize, diffraction, point_statistics, structure_factor, window_variance


class GeometryTests(unittest.TestCase):
    def test_requested_coverage_rounds_up_to_sufficient_hole_count(self):
        g = Geometry(fill_fraction=0.30)
        self.assertEqual(g.count, 425)
        self.assertGreaterEqual(g.actual_fill_fraction, 0.30)

    def test_invalid_geometry_and_conflicting_specifications(self):
        for kwargs in ({"diameter_um": -1}, {"separation_um": 0.2},
                       {"pixel_um": 0.03}, {"count": 0}, {"count": 1.5},
                       {"count": 1, "fill_fraction": 0.2},
                       {"count": 100000}, {"width_um": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Geometry(**kwargs)

    def test_containment_is_based_on_radius_and_spacing_on_centers(self):
        g = Geometry(width_um=2, height_um=1, diameter_um=0.2,
                     separation_um=0.4, pixel_um=0.1, count=2)
        validate_centers(np.array([[0.1, 0.1], [0.5, 0.1]]), g)
        for bad in (np.array([[0.09, 0.1], [0.5, 0.1]]),
                    np.array([[0.1, 0.1], [0.49, 0.1]])):
            with self.assertRaises(ValueError):
                validate_centers(bad, g)

    def test_sampler_returns_reproducible_valid_continuous_layouts(self):
        g = Geometry(width_um=2, height_um=2, diameter_um=0.15,
                     separation_um=0.3, pixel_um=0.01, count=12)
        kwargs = dict(chains=2, seed=123, burn_sweeps=50, sample_sweeps=40,
                      snapshots=2, relax_steps=100, init_attempts=4, use_jax=False)
        first = generate_designs(g, **kwargs)
        second = generate_designs(g, **kwargs)
        np.testing.assert_array_equal(first.centers, second.centers)
        self.assertEqual(first.centers.shape, (2, 12, 2))
        for centers in first.centers:
            validate_centers(centers, g)
        self.assertFalse(np.array_equal(first.centers[0], first.centers[1]))


class OpticsTests(unittest.TestCase):
    def test_single_hole_uses_pixel_centers_and_pi_phase(self):
        g = Geometry(width_um=1, height_um=1, diameter_um=0.4,
                     separation_um=0.4, pixel_um=0.1, count=1)
        t = rasterize(np.array([[0.5, 0.5]]), g)
        self.assertEqual(t.shape, (10, 10))
        self.assertEqual(int(np.count_nonzero(t == 1)), 12)
        self.assertEqual(t[0, 0], -1)
        np.testing.assert_array_equal(np.abs(t), np.ones_like(t))

    def test_fft_parseval_dc_and_padding(self):
        # Half holes, half solid: equal amplitude and exactly zero DC.
        t = np.array([[1., 1.], [-1., -1.]])
        for pad in (1, 2):
            d = diffraction(t, pixel_um=0.1, pad_factor=pad, backend="numpy")
            self.assertAlmostEqual(float(d["power"].sum()), 1.0, places=12)
            self.assertAlmostEqual(float(d["dc_power"]), 0.0, places=12)
        solid = diffraction(-np.ones((4, 4)), pixel_um=0.1, backend="numpy")
        self.assertAlmostEqual(float(solid["power"].max()), 1.0)
        self.assertAlmostEqual(float(solid["fluctuation_power"].sum()), 0.0)

    def test_jax_fft_matches_numpy_when_available(self):
        import importlib.util
        if importlib.util.find_spec("jax") is None:
            self.skipTest("JAX optional")
        t = np.array([[[1., -1.], [1., 1.]], [[-1., 1.], [1., -1.]]])
        a = diffraction(t, 0.1, backend="numpy")
        b = diffraction(t, 0.1, backend="jax")
        np.testing.assert_allclose(a["power"], b["power"], atol=2e-7)

    def test_jax_fft_preserves_precision_without_running_initializer(self):
        import importlib.util
        if importlib.util.find_spec("jax") is None:
            self.skipTest("JAX optional")
        import jax
        jax.config.update("jax_enable_x64", False)
        t = np.random.default_rng(51).choice([-1., 1.], size=(31, 29))
        result = diffraction(t, 0.01, backend="jax")
        expected = diffraction(t, 0.01, backend="numpy")
        self.assertEqual(result["power"].dtype, np.float64)
        np.testing.assert_allclose(result["power"], expected["power"], rtol=1e-10, atol=1e-14)

    def test_large_single_hole_pixel_area_converges(self):
        g = Geometry(count=1)
        t = rasterize(np.array([[5., 5.]]), g)
        self.assertLess(abs(np.mean(t == 1) - g.actual_fill_fraction), 0.0001)


class StatisticsTests(unittest.TestCase):
    def test_count_window_reference_uses_same_translation_estimator(self):
        g = Geometry(count=100)
        p = np.random.default_rng(12).random((100, 2))*g.center_span_um + g.diameter_um/2
        stats = window_variance(p, g, seed=25, windows=1500, reference_realizations=40)
        # At side=0.6*support, the joint-binomial value 0.64 is the wrong
        # reference for variance across translated windows of one fixed pattern.
        self.assertGreater(stats["reference_fano_mean"][-1], 0.25)
        self.assertLess(stats["reference_fano_mean"][-1], 0.48)

    def test_count_windows_fit_center_support_even_if_spacing_exceeds_it(self):
        g = Geometry(width_um=1, height_um=1, count=1, separation_um=1)
        stats = window_variance(np.array([[0.5, 0.5]]), g)
        self.assertTrue(np.all(stats["window_side_um"] < 0.7))

    def test_translation_edge_correction_recovers_independent_points(self):
        # Missing rectangular overlap weights depress the large-r bins.
        rng = np.random.default_rng(42)
        centers = rng.random((1800, 2)) * [9.7, 9.7] + 0.15
        stats = point_statistics(centers, Geometry(count=180), bins=24)
        r, gr = stats["r_um"], stats["g_r"]
        self.assertLess(abs(np.mean(gr[(r > 0.4) & (r < 4)]) - 1), 0.04)
        self.assertLess(abs(stats["K_um2"][-1] / (np.pi * stats["r_edges_um"][-1]**2) - 1), 0.04)

    def test_pair_statistics_measure_actual_hard_exclusion(self):
        g = Geometry(count=4)
        p = np.array([[1., 1.], [2., 1.], [1., 2.], [2., 2.]])
        stats = point_statistics(p, g, bins=100)
        np.testing.assert_allclose(stats["nearest_um"], 1)
        self.assertTrue(np.all(stats["g_r"][stats["r_edges_um"][1:] < 1] == 0))

    def test_window_corrected_structure_factor_has_zero_dc(self):
        g = Geometry(count=2)
        sf = structure_factor(np.array([[1., 1.], [3., 4.]]), g, size=17)
        self.assertAlmostEqual(float(sf["S_connected"][8, 8]), 0.0, places=9)
        np.testing.assert_allclose(sf["S_connected"], sf["S_connected"][::-1, ::-1], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
