"""Compare GP-derived and trajectory-derived radius-of-gyration distributions.

For every experimental SAXS dataset with a cached GP fit
(outputs/databank_quality/<experiment>/saxs_gp_rg_samples.csv) and every
linked simulation carrying a gmx gyrate trace (gyrate.xvg), estimates both Rg
distributions on a common grid and compares them with KL divergence in both
directions plus the Jensen-Shannon divergence (rg_kl.py).

The moment route is complemented by the Guinier route (guinier_uq): a Guinier
fit to the GP predictive mean on q <= --guinier-q-max, with its first-order
error propagated to an Rg distribution. rg_kl_scores.csv therefore carries
guinier_rg_* columns plus gui_js_divergence (simulation trace vs Guinier Rg
distribution), and each plot shows the Guinier Rg line as well.

Writes, under outputs/rg_kl:

- rg_kl_scores.csv: one row per simulation-experiment pair.
- rg_kl_<experiment>.png: experimental GP Rg density with every linked
  simulation's density colored by its Jensen-Shannon score (green = close).

Run from the repository root:

    MPLCONFIGDIR=IDPs/.mplconfig IDPs/.venv/bin/python IDPs/run_rg_kl.py \
      [--burn-in-ps 10000] [--no-plots]
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT_DEFAULT = HERE.parents[3]
for entry in (str(HERE), str(ROOT_DEFAULT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from guinier_uq import fixed_zero_guinier, lowq_curve_samples  # noqa: E402
from rg_kl import (  # noqa: E402
    densify_pair,
    js_divergence,
    load_gp_rg_samples,
    read_gyrate_xvg,
    rg_kl_comparison,
)
from run_gp_quality import linked_simulations, safe_name  # noqa: E402

FIELDS = [
    "experiment",
    "system",
    "simulation_id",
    "simulation_path",
    "n_exp_draws",
    "n_sim_frames",
    "exp_rg_median_nm",
    "exp_rg_p025_nm",
    "exp_rg_p975_nm",
    "sim_rg_median_nm",
    "sim_rg_p025_nm",
    "sim_rg_p975_nm",
    "kl_sim_to_exp",
    "kl_exp_to_sim",
    "js_divergence",
    "rg_median_diff_nm",
    "sim_fraction_in_exp_i95",
    "exp_fraction_in_sim_i95",
    "guinier_rg_median_nm",
    "guinier_rg_p025_nm",
    "guinier_rg_p975_nm",
    "gui_js_divergence",
    "guinier_q_max_per_A",
    "guinier_cutoff_q_rg",
    "guinier_q_points",
]


def plot_experiment(experiment_id, exp_draws, guinier_rg, pairs, output_file, gui_draws, cutoff_label):
    """pairs: list of (label, js_score, (grid, density_exp, density_sim))."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.cm as cm
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    order = np.argsort([score for _, score, _ in pairs])
    pairs = [pairs[index] for index in order]
    scores = np.array([score for _, score, _ in pairs])
    lowest, highest = scores.min(), scores.max()
    if np.isclose(lowest, highest):
        highest = lowest + 1e-9
    norm = Normalize(lowest, highest)
    colormap = plt.get_cmap("RdYlGn_r")

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    exp_grid, exp_density, _ = pairs[0][2]
    moment_label = f"GP moment posterior ({np.median(exp_draws):.2f} nm)"
    ax.fill_between(exp_grid, exp_density, alpha=0.3, color="C0", label=moment_label)
    ax.plot(exp_grid, exp_density, color="C0", lw=1.5)
    for _, score, (sim_grid, _, sim_density) in pairs:
        ax.plot(sim_grid, sim_density, lw=1.0, alpha=0.8, color=colormap(norm(score)))
    ax.set(
        xlabel=r"Radius of gyration (nm)",
        ylabel=r"Probability density (nm$^{-1}$)",
        title=f"{experiment_id}: GP Rg posterior vs {len(pairs)} simulation trajectories",
    )
    if guinier_rg is not None:
        median, lower, upper = guinier_rg
        ax.axvspan(
            lower,
            upper,
            color="C5",
            alpha=0.18,
        )
        ax.axvline(
            median,
            color="C5",
            lw=1.5,
            ls="--",
        )
    if gui_draws is not None:
        ax.hist(
            gui_draws,
            bins=30,
            density=True,
            histtype="step",
            color="C5",
            label=f"Guinier histogram ({np.median(gui_draws):.2f} nm)",
        )
    ax.text(0.02, 0.02, cutoff_label, transform=ax.transAxes, fontsize=8)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.colorbar(
        cm.ScalarMappable(norm=norm, cmap=colormap), ax=ax, label="Jensen-Shannon divergence (nats, lower = closer)"
    )
    fig.savefig(output_file, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs/databank_quality")
    parser.add_argument("--scores-dir", type=Path, default=HERE / "outputs/rg_kl")
    parser.add_argument("--grid-points", type=int, default=501)
    parser.add_argument("--max-draws", type=int, default=50000, help="Cap on GP draws per density")
    parser.add_argument("--max-frames", type=int, default=50000, help="Cap on trajectory frames per density")
    parser.add_argument("--guinier-q-max", type=float, help="Optional additional cutoff cap in inverse Å")
    parser.add_argument(
        "--guinier-curve-samples",
        type=int,
        default=800,
        help="Posterior-predictive low-q curve samples, each Guinier-fitted",
    )
    parser.add_argument("--burn-in-ps", type=float, default=0.0, help="Discard early trajectory frames")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--experiment", action="append", help="Restrict to this experiment; may be repeated")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    args.root = args.root.resolve()
    (args.scores_dir).mkdir(parents=True, exist_ok=True)

    links = list(linked_simulations(args.root))
    experiment_ids = sorted({experiment for experiment, _, _ in links})
    if args.experiment:
        requested = set(args.experiment)
        missing = requested.difference(experiment_ids)
        if missing:
            raise ValueError(f"unknown experiment(s): {', '.join(sorted(missing))}")
        experiment_ids = [experiment for experiment in experiment_ids if experiment in requested]
    print(f"{len(experiment_ids)} linked experimental SAXS dataset(s)")

    rows = []
    for experiment_id in experiment_ids:
        fit_dir = args.output_dir / safe_name(experiment_id)
        rg_file = fit_dir / "saxs_gp_rg_samples.csv"
        if not rg_file.exists():
            print(f"{experiment_id}: no cached GP Rg samples at {rg_file}, skipping", flush=True)
            continue
        exp_draws = load_gp_rg_samples(str(fit_dir))
        print(f"{experiment_id}: {len(exp_draws)} GP Rg draws", flush=True)
        gui_draws = None
        reference = float(np.median(exp_draws))
        data = np.genfromtxt(fit_dir / "saxs_gp_intensity.csv", delimiter=",", names=True)
        q = data["q_per_A"]
        cap = min(1.3 / (10 * reference), args.guinier_q_max or np.inf)
        q_max = float(max(0.5 / (10 * reference), q[3]))
        q_use = q[q <= min(q_max, cap)]
        cutoff_label = "Guinier unavailable: fewer than 4 points within the cutoff cap"
        cutoff = float(q_use[-1] * 10 * reference) if len(q_use) else np.nan
        if q_max <= cap:
            with (
                np.load(fit_dir / "saxs_gp_covariance.npz") as cov,
                np.load(fit_dir / "saxs_gp_hyperparameters.npz") as hyper,
            ):
                curves, window = lowq_curve_samples(
                    cov["r_A"],
                    q,
                    data["noisy_I"],
                    hyper["chain"],
                    q_max,
                    subsample=max(4, args.guinier_curve_samples // 2),
                    seed=args.seed,
                    subtract_background=True,
                )
            estimates = np.array([fixed_zero_guinier(curve, q[window], reference) for curve in curves])
            valid = estimates[np.isfinite(estimates)]
            if len(valid) >= 20:
                gui_draws = valid
                cutoff_label = f"actual qRg={cutoff:.2f}, {len(window)} points"
            else:
                cutoff_label = "Guinier unavailable: fewer than 20 valid fits"
        print(f"{experiment_id}: {cutoff_label}", flush=True)
        sims = [(experiment, metadata, saxs) for experiment, metadata, saxs in links if experiment == experiment_id]
        pair_rows = []
        for _, metadata, saxs_path in sims:
            label = f"{metadata.get('SYSTEM', '?')}:{metadata.get('ID', '?')}"
            gyrate = saxs_path.parent / "gyrate.xvg"
            if not gyrate.exists():
                print(f"  {label}: gyrate.xvg missing, skipping", flush=True)
                continue
            _, trace = read_gyrate_xvg(str(gyrate), burn_in_ps=args.burn_in_ps)
            if len(trace) < 10:
                print(f"  {label}: fewer than 10 trace frames after burn-in, skipping", flush=True)
                continue
            try:
                metrics = rg_kl_comparison(
                    exp_draws,
                    trace,
                    grid_points=args.grid_points,
                    max_draws=args.max_draws,
                    max_frames=args.max_frames,
                    seed=args.seed,
                )
            except ValueError as error:
                print(f"  {label}: {error}, skipping", flush=True)
                continue
            if gui_draws is not None and len(gui_draws) >= 20:
                gui_grid, gui_density, sim_density, _, _ = densify_pair(
                    gui_draws,
                    trace,
                    grid_points=args.grid_points,
                    max_draws=max(2000, len(gui_draws) // 4),
                    max_frames=args.max_frames,
                    seed=args.seed,
                )
                metrics["gui_js_divergence"] = js_divergence(sim_density, gui_density, gui_grid)
            else:
                metrics["gui_js_divergence"] = float("nan")
            pair_rows.append((label, metadata, str(saxs_path.parent.relative_to(args.root)), metrics))
        if not pair_rows:
            continue
        gui_stats = (
            [float(v) for v in np.quantile(gui_draws, [0.025, 0.5, 0.975])]
            if gui_draws is not None
            else [float("nan")] * 3
        )
        rows.extend(
            {
                "experiment": experiment_id,
                "system": metadata.get("SYSTEM"),
                "simulation_id": metadata.get("ID"),
                "simulation_path": sim_path,
                **{key: value for key, value in metrics.items() if key != "densities"},
                "guinier_q_max_per_A": q_use[-1] if gui_draws is not None else np.nan,
                "guinier_cutoff_q_rg": cutoff if gui_draws is not None else np.nan,
                "guinier_q_points": len(q_use),
                "guinier_rg_median_nm": gui_stats[1],
                "guinier_rg_p025_nm": gui_stats[0],
                "guinier_rg_p975_nm": gui_stats[2],
            }
            for _, metadata, sim_path, metrics in pair_rows
        )
        if not args.no_plots:
            guinier_rg = (gui_stats[1], gui_stats[0], gui_stats[2]) if gui_draws is not None else None
            plot_experiment(
                experiment_id,
                exp_draws,
                guinier_rg,
                [(label, metrics["js_divergence"], metrics["densities"]) for label, _, _, metrics in pair_rows],
                args.scores_dir / f"rg_kl_{safe_name(experiment_id)}.png",
                gui_draws,
                cutoff_label,
            )
        print(f"{experiment_id}: compared {len(pair_rows)} simulations", flush=True)

    scores = args.scores_dir / "rg_kl_scores.csv"
    with scores.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Wrote {len(rows)} comparisons to {scores}")


if __name__ == "__main__":
    main()
