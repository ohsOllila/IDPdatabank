"""Recover the known radius of gyration of a uniform sphere from synthetic SAXS."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from guinier_uq import fast_guinier, fixed_zero_guinier, lowq_curve_samples
from run_rg_kl import load_gp_rg_samples
from scipy.special import spherical_jn

from fairmd.idp.saxs_gp_fit import fit_saxs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--reuse-fit", action="store_true", help="Reuse the saved sphere GP fit")
    args = parser.parse_args()
    outputs = Path(__file__).resolve().parent / "outputs"
    dest = outputs / "rg_kl/sphere"
    dest.mkdir(parents=True, exist_ok=True)
    grid = outputs / "databank_quality/SASDQK7/saxs_gp_intensity.csv"
    q = np.genfromtxt(grid, delimiter=",", names=True)["q_per_A"]
    radius, sigma, seed = 40.0, 0.004, 43
    truth_rg = np.sqrt(3 / 5) * radius / 10
    x = q * radius
    truth = np.ones_like(x)
    nonzero = x != 0
    truth[nonzero] = (3 * spherical_jn(1, x[nonzero]) / x[nonzero]) ** 2
    observed = truth + np.random.default_rng(seed).normal(0, sigma, len(q))
    if args.reuse_fit:
        fit = json.loads((dest / "saxs_gp_fit.json").read_text())
        data = np.genfromtxt(dest / "sphere_intensity.csv", delimiter=",", names=True)
        if not (np.array_equal(data["q_per_A"], q) and np.array_equal(data["I_observed"], observed)):
            raise ValueError("Saved sphere data do not match benchmark inputs")
    else:
        np.savetxt(
            dest / "sphere_intensity.csv",
            np.column_stack((q, truth, observed)),
            delimiter=",",
            header="q_per_A,I_exact,I_observed",
            comments="",
        )
        fit = fit_saxs(q, observed, dest, samples=args.samples, warmup=args.warmup, seed=seed, reference_rg_nm=truth_rg)
    q_max = 1.3 / (10 * truth_rg)
    with np.load(dest / "saxs_gp_hyperparameters.npz") as hyper, np.load(dest / "saxs_gp_covariance.npz") as covariance:
        curves, window = lowq_curve_samples(
            covariance["r_A"], q, observed, hyper["chain"], q_max, seed=seed, subtract_background=True
        )
    sweep = []
    for cutoff in (0.5, 0.7, 1.0, 1.3):
        keep = q[window] <= cutoff / (10 * truth_rg)
        q_low = q[window][keep]
        for method in ("fixed zero", "free"):
            draws = np.array(
                [
                    fixed_zero_guinier(curve[keep], q_low, truth_rg)
                    if method == "fixed zero"
                    else fast_guinier(curve[keep], q_low, (1, 0, (10 * truth_rg) ** 2))
                    for curve in curves
                ]
            )
            valid = np.isfinite(draws)
            lo, median, hi = np.quantile(draws[valid], [0.025, 0.5, 0.975])
            sweep.append(
                dict(
                    cutoff_q_rg=cutoff,
                    q_points=len(q_low),
                    background=method,
                    median_nm=median,
                    interval_95_nm=[lo, hi],
                    error_nm=median - truth_rg,
                    valid_fraction=float(valid.mean()),
                    covers_truth=bool(lo <= truth_rg <= hi),
                )
            )
            if method == "fixed zero" and cutoff == 0.5:
                guinier = draws[valid]
    moments = load_gp_rg_samples(str(dest))
    report = {
        "radius_A": radius,
        "true_rg_nm": truth_rg,
        "dmax_A": 2 * radius,
        "noise_sd": sigma,
        "seed": seed,
        "q_grid": "SASDQK7 cached GP grid",
        "guinier_histogram_cutoff_q_rg": 0.5,
        "guinier_sweep_max_q_per_A": q_max,
        "guinier_cutoff_sweep": sweep,
        "nuts_diagnostics_passed": fit["inference"]["diagnostic_checks_passed"],
    }
    fig, axes = plt.subplots(1, 4, figsize=(17, 4), layout="constrained")
    intensity = np.genfromtxt(dest / "saxs_gp_intensity.csv", delimiter=",", names=True)
    axes[0].plot(q, observed, ".", ms=2, label="Synthetic observations")
    axes[0].plot(q, intensity["I_mean"], label="GP mean")
    axes[0].plot(q, truth, "--", label="Exact sphere")
    axes[0].set(xlabel=r"$q$ (Å$^{-1}$)", ylabel="Normalized intensity")
    real = np.genfromtxt(dest / "saxs_gp_real_space.csv", delimiter=",", names=True)
    r = real["r_A"]
    u = r / radius
    density = np.where(u <= 2, 3 * u**2 * (1 - 0.75 * u + u**3 / 16) / radius, 0)
    np.savetxt(
        dest / "sphere_pair_distance.csv",
        np.column_stack((r, density)),
        delimiter=",",
        header="r_A,P_exact",
        comments="",
    )
    axes[1].plot(r / 10, real["P_mean"] * 10, label="GP mean")
    axes[1].plot(r / 10, density * 10, "--", label="Exact sphere")
    axes[1].axvline(2 * radius / 10, color="0.5", ls=":", label="Sphere diameter")
    axes[1].set(xlabel="Pair distance (nm)", ylabel="P(r) (per nm)", xlim=(0, 16))
    for label, draws in (("P(r) moments", moments), (r"Guinier, zero background ($q_{max}R_g=0.5$)", guinier)):
        lo, median, hi = np.quantile(draws, [0.025, 0.5, 0.975])
        report[label] = dict(
            median_nm=median,
            interval_95_nm=[lo, hi],
            error_nm=median - truth_rg,
            covers_truth=bool(lo <= truth_rg <= hi),
        )
        axes[2].hist(draws, bins=40, density=True, histtype="step", label=label)
    axes[2].axvline(truth_rg, ls="--", color="black", label="Exact sphere")
    axes[2].set(xlabel="Radius of gyration (nm)", ylabel="Posterior density")
    for method in ("fixed zero", "free"):
        rows = [row for row in sweep if row["background"] == method]
        cutoffs = [row["cutoff_q_rg"] for row in rows]
        lo, hi = np.array([row["interval_95_nm"] for row in rows]).T
        axes[3].plot(cutoffs, [row["median_nm"] for row in rows], "o-", label=method)
        axes[3].fill_between(cutoffs, lo, hi, alpha=0.15)
    axes[3].axhline(truth_rg, ls="--", color="black", label="Exact sphere")
    axes[3].set(xlabel=r"$q_{max} R_g$ (true)", ylabel="Guinier radius (nm)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.savefig(dest / "sphere_rg.png", dpi=250)
    plt.close(fig)
    (dest / "sphere_rg_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
