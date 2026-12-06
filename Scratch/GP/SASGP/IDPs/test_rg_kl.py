"""Tests for rg_kl: trace reading, KDE densities, and KL/JS math."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

trapezoid = getattr(np, "trapezoid", np.trapz)

from rg_kl import (  # noqa: E402
    densify_pair,
    js_divergence,
    kl_divergence,
    load_gp_rg_samples,
    read_gyrate_xvg,
    rg_kl_comparison,
)


class GyrateReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "gyrate.xvg"

    def test_read_gyrate_xvg_and_burn_in(self):
        self.path.write_text(
            "# gheader comment\n@    title \"Radius of gyration\"\n@    xaxis label Time\n"
            "0.0 1.0 0.9 0.5 0.9\n10.0 1.1 0.95 0.55 0.93\n20.0 1.2 1.0 0.6 0.98\n"
            "not a number row\n"
        )
        t, rg = read_gyrate_xvg(str(self.path))
        np.testing.assert_array_equal(t, [0.0, 10.0, 20.0])
        np.testing.assert_allclose(rg, [1.0, 1.1, 1.2])
        t, rg = read_gyrate_xvg(str(self.path), burn_in_ps=15.0)
        np.testing.assert_array_equal(t, [20.0])
        np.testing.assert_allclose(rg, [1.2])

    def test_load_gp_rg_samples_drops_invalid(self):
        data = (
            "I0_au,M2_au_nm2,Rg_nm,valid_moments,hyperparameter_draw\n"
            "1000,300,2.0,1,0\n1000,-50,nan,0,0\n1000,350,2.5,1,0\n"
        )
        (Path(self.tmp.name) / "saxs_gp_rg_samples.csv").write_text(data)
        rg = load_gp_rg_samples(self.tmp.name)
        np.testing.assert_allclose(rg, [2.0, 2.5])


class DivergenceMathTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_kl_zero_for_identical_densities(self):
        values = self.rng.normal(2.0, 0.5, 5000)
        grid, density, _, _, _ = densify_pair(values, values)
        self.assertAlmostEqual(kl_divergence(density, density, grid), 0.0, places=12)
        self.assertAlmostEqual(js_divergence(density, density, grid), 0.0, places=12)

    def test_js_is_bounded_and_symmetric(self):
        a = self.rng.normal(2.0, 0.4, 5000)
        b = self.rng.normal(2.6, 0.5, 5000)
        grid, da, db, _, _ = densify_pair(a, b)
        self.assertAlmostEqual(js_divergence(da, db, grid), js_divergence(db, da, grid), places=12)
        self.assertLessEqual(js_divergence(da, db, grid) + 1e-12, np.log(2.0))

    def test_kl_matches_analytic_gaussian_value(self):
        # KL(N(0,1) || N(1,1)) = 0.5 nats.
        first = self.rng.normal(0.0, 1.0, 200000)
        second = self.rng.normal(1.0, 1.0, 200000)
        grid, d_first, d_second, _, _ = densify_pair(first, second, grid_points=1001)
        estimated = kl_divergence(d_first, d_second, grid)
        self.assertAlmostEqual(estimated, 0.5, delta=0.05)

    def test_kl_stays_finite_when_other_density_is_zero(self):
        # p has subnormal-scale mass where q is exactly zero: no -inf, KL >= 0.
        grid = np.linspace(0.0, 10.0, 201)
        p = np.full_like(grid, 1e-300)
        p[100] = 1.0
        q = np.zeros_like(grid)
        q[100] = 1.0
        value = kl_divergence(p, q, grid)
        self.assertTrue(np.isfinite(value))
        self.assertGreaterEqual(value, -1e-12)

    def test_kl_positive_for_different_distributions(self):
        a = self.rng.normal(2.0, 0.3, 5000)
        b = self.rng.normal(3.0, 0.3, 5000)
        grid, da, db, _, _ = densify_pair(a, b)
        self.assertGreater(kl_divergence(da, db, grid), 0.0)
        self.assertGreater(kl_divergence(db, da, grid), 0.0)


class ComparisonTests(unittest.TestCase):
    def test_summary_statistics_and_fractions(self):
        rng = np.random.default_rng(11)
        exp_draws = rng.normal(4.7, 0.25, 20000)
        sim_trace = rng.normal(4.7, 0.25, 30000)
        metrics = rg_kl_comparison(exp_draws, sim_trace, max_draws=5000, max_frames=5000)
        self.assertEqual(metrics["n_exp_draws"], 5000)
        self.assertEqual(metrics["n_sim_frames"], 5000)
        self.assertAlmostEqual(metrics["exp_rg_median_nm"], 4.7, delta=0.05)
        self.assertLess(metrics["js_divergence"], 0.05)
        self.assertGreater(metrics["sim_fraction_in_exp_i95"], 0.9)
        grid, density_exp, density_sim = metrics["densities"]
        np.testing.assert_allclose(trapezoid(density_exp, grid), 1.0, rtol=1e-6)
        np.testing.assert_allclose(trapezoid(density_sim, grid), 1.0, rtol=1e-6)

    def test_shifted_distributions_widen_kl(self):
        rng = np.random.default_rng(12)
        close = rng.normal(4.7, 0.25, 8000)
        far = rng.normal(5.9, 0.25, 8000)
        base = rng.normal(4.7, 0.25, 8000)
        near = rg_kl_comparison(close, rng.normal(4.75, 0.25, 8000), max_draws=4000, max_frames=4000)
        far_metrics = rg_kl_comparison(base, far, max_draws=4000, max_frames=4000)
        self.assertGreater(far_metrics["js_divergence"], near["js_divergence"])
        self.assertGreater(abs(far_metrics["rg_median_diff_nm"]), abs(near["rg_median_diff_nm"]))

    def test_constant_values_raise(self):
        with self.assertRaises(ValueError):
            rg_kl_comparison(np.full(100, 2.0), np.full(100, 2.5))


if __name__ == "__main__":
    unittest.main()
