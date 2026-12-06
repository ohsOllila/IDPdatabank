"""Tests for guinier_uq: recovery of a known Rg and the _plot_fit interface."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from guinier_uq import guinier, guinier_draws, guinier_fit  # noqa: E402


def synthetic_curve(rg_nm=3.2, i0=10000.0, background=1500.0, q_max=0.3, n=150, noise=0.0, seed=3):
    q = np.linspace(0.006, q_max, n)
    rg2_A2 = (rg_nm * 10) ** 2
    mean = i0 * np.exp(-rg2_A2 * q**2 / 3.0) + background
    if noise > 0:
        mean = mean + np.random.default_rng(seed).normal(0.0, noise, n)
    return q, mean


class GuinierFitTests(unittest.TestCase):
    def test_recovers_known_rg_clean(self):
        q, mean = synthetic_curve(rg_nm=3.2, noise=0.0)
        cov = np.zeros((len(q), len(q)))
        np.fill_diagonal(cov, 1e-6)
        result = guinier_fit(q, mean, cov, q_max=0.12)
        self.assertAlmostEqual(result["Rg_nm"], 3.2, delta=0.05)
        self.assertGreater(result["Rg_sd_nm"], 0.0)
        self.assertLess(result["Rg_sd_nm"], 0.3)
        low, high = result["interval_95_nm"]
        self.assertLess(low, 3.2)
        self.assertGreater(high, 3.2)

    def test_noisy_curve_stays_within_interval(self):
        q, mean = synthetic_curve(rg_nm=3.2, noise=800.0)
        cov = np.diag(np.full(len(q), 800.0**2))
        result = guinier_fit(q, mean, cov, q_max=0.12)
        self.assertLess(abs(result["Rg_nm"] - 3.2), 5 * result["Rg_sd_nm"] + 0.2)

    def test_window_too_short_raises(self):
        q, mean = synthetic_curve(q_max=0.3, n=150)
        with self.assertRaises(ValueError):
            guinier_fit(q, mean, np.eye(len(q)), q_max=0.01)

    def test_matches_plot_fit_unpacking(self):
        q, mean = synthetic_curve(rg_nm=3.2, noise=0.0)
        cov = np.diag(np.full(len(q), 1.0))
        guinier_result, *_rest = guinier(q, mean, cov, 0.12)
        self.assertIn("Rg_nm", guinier_result)
        self.assertIn("Rg_sd_nm", guinier_result)
        self.assertIn("interval_95_nm", guinier_result)

    def test_draws_concentrated_around_estimate(self):
        q, mean = synthetic_curve(rg_nm=3.2, noise=0.0)
        cov = np.zeros((len(q), len(q)))
        np.fill_diagonal(cov, 1e-6)
        draws, result = guinier_draws(q, mean, cov, q_max=0.12, n_samples=5000)
        self.assertEqual(len(draws), 5000)
        self.assertAlmostEqual(np.median(draws), result["Rg_nm"], delta=0.02)
        self.assertGreater(np.std(draws), 0.0)


class PosteriorGuinierPipelineTests(unittest.TestCase):
    """Near-hermetic: builds a small synthetic cached fit directory."""

    def setUp(self):
        import tempfile
        from pathlib import Path

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fit_dir = Path(self.tmp.name) / "fit"
        self.fit_dir.mkdir()

        rng = np.random.default_rng(17)
        r = np.linspace(0.0, 300.0, 81)
        q = np.linspace(0.005, 0.35, 50)
        sigma = 22.0  # A
        self.rg_truth_nm = sigma * np.sqrt(1.5) / 10.0
        dr = r[1]
        weights = np.full_like(r, dr)
        weights[[0, -1]] *= 0.5
        H = np.sinc(np.outer(q, r) / np.pi) * weights[None, :]
        truth = 0.35 * r**2 * np.exp(-r**2 / (2 * sigma**2))
        background = 120.0
        y = H @ truth + background + rng.normal(0.0, 40.0, len(q))

        amp0 = 0.35 * truth.max() / np.max(1.0)  # order-of-magnitude anchor
        rows = []
        for amp in (amp0 * 0.85, amp0, amp0 * 1.15, amp0 * 1.3):
            rows.append([amp, 40.0 * rng.uniform(0.9, 1.1), 20.0 * rng.uniform(0.9, 1.1),
                         80.0 * rng.uniform(0.9, 1.1), 40.0])
        chain = np.ascontiguousarray(np.array(rows))
        np.savez_compressed(self.fit_dir / "saxs_gp_hyperparameters.npz",
                            raw_chain=chain, chain=chain,
                            names=np.array(["amplitude", "ell_A", "r0_A", "R_A", "noise_sigma"]))
        np.savez_compressed(self.fit_dir / "saxs_gp_covariance.npz",
                            r_A=r, q_per_A=q,
                            covariance_q=np.zeros((len(q), len(q))),
                            within_variance_q=np.zeros(len(q)),
                            between_variance_q=np.zeros(len(q)),
                            within_variance_r=np.zeros(len(r)),
                            between_variance_r=np.zeros(len(r)))
        i_mean = H @ truth + background
        np.savetxt(
            self.fit_dir / "saxs_gp_intensity.csv",
            np.column_stack([q, y, i_mean, np.full_like(q, 40.0),
                             np.full_like(q, 40.0), i_mean - 80.0, i_mean + 80.0]),
            delimiter=",",
            header="q_per_A,noisy_I,I_mean,I_predictive_sd,I_latent_sd,I_lower_95,I_upper_95",
            comments="",
        )

    def test_posterior_draws_recover_truth_and_cache(self):
        from guinier_uq import posterior_guinier_draws

        draws, info = posterior_guinier_draws(str(self.fit_dir), q_max=0.12, subsample=4, per_draw=2)
        self.assertGreater(draws.size, 0)
        self.assertGreater(info["valid_fraction"], 0.5)
        self.assertAlmostEqual(np.median(draws), self.rg_truth_nm, delta=0.6)
        self.assertTrue(self.fit_dir.joinpath("saxs_gp_guinier_draws.npz").exists())
        again, info2 = posterior_guinier_draws(str(self.fit_dir), q_max=0.12, subsample=4, per_draw=2)
        self.assertTrue(info2.get("from_cache"))
        np.testing.assert_array_equal(again, draws)

    def test_wrong_q_max_bypasses_cache(self):
        from guinier_uq import posterior_guinier_draws

        first, _ = posterior_guinier_draws(str(self.fit_dir), q_max=0.12, subsample=4, per_draw=2)
        second, info2 = posterior_guinier_draws(str(self.fit_dir), q_max=0.15, subsample=4, per_draw=2)
        self.assertFalse(info2.get("from_cache"))
        self.assertGreater(second.size, 0)


if __name__ == "__main__":
    unittest.main()
