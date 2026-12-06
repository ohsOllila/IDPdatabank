"""KL-divergence comparison of radius-of-gyration distributions.

Each simulation-experiment pair yields two Rg distributions (both in nm):

- GP/experiment side: the hyperparameter-marginalized Rg draws propagated from
  the GP fit of the experimental SAXS curve (saxs_gp_rg_samples.csv, written
  by fairmd.idp.saxs_gp_fit.fit_saxs; Rg^2 = M2/(2 M0) per Guinier).
- Simulation side: the per-frame total radius of gyration from the GROMACS
  gmx gyrate trace gyrate.xvg stored in the simulation folder.

Both are estimated as Gaussian-KDE densities (Silverman bandwidth) on a
common grid and compared with the KL divergence in both directions plus the
symmetric Jensen-Shannon divergence, all in nats. Frame-to-frame temporal
autocorrelation shrinks the effective sample size of the simulation trace but
does not bias the ergodic density estimate.
"""

import os

import numpy as np
from scipy.stats import gaussian_kde


def read_gyrate_xvg(path, burn_in_ps=0.0):
    """Read the total Rg trace from a gmx gyrate xvg: (t_ps, rg_nm).

    Column layout is Time (ps), Rg total (nm), Rg x, Rg y, Rg z; header,
    comment, and plot-modifier lines are skipped. Frames with time below
    burn_in_ps are dropped.
    """
    times, rg = [], []
    with open(path) as handle:
        for line in handle:
            if line.startswith(("#", "@")):
                continue
            fields = line.split()
            if len(fields) < 2:
                continue
            try:
                times.append(float(fields[0]))
                rg.append(float(fields[1]))
            except ValueError:
                continue
    t = np.asarray(times, float)
    r = np.asarray(rg, float)
    keep = np.isfinite(t) & np.isfinite(r) & (t >= burn_in_ps)
    return t[keep], r[keep]


def load_gp_rg_samples(fit_dir):
    """Valid Rg draws (nm) from a fit directory's saxs_gp_rg_samples.csv."""
    data = np.genfromtxt(os.path.join(fit_dir, "saxs_gp_rg_samples.csv"), delimiter=",", names=True)
    rg = data["Rg_nm"][data["valid_moments"] > 0.5]
    rg = rg[np.isfinite(rg)]
    if len(rg) == 0:
        raise ValueError("no valid Rg draws in " + os.path.join(fit_dir, "saxs_gp_rg_samples.csv"))
    return rg


def subsample(values, maximum, seed=0):
    """Deterministic fixed-size subsample for capping KDE cost."""
    values = np.asarray(values, float)
    if maximum is None or len(values) <= maximum:
        return values
    indices = np.random.default_rng(seed).choice(len(values), size=maximum, replace=False)
    return values[np.sort(indices)]


def silverman_bandwidth(values):
    """Silverman's rule-of-thumb 1-D KDE bandwidth."""
    n = len(values)
    std = values.std(ddof=1)
    iqr = np.quantile(values, 0.75) - np.quantile(values, 0.25)
    scale = min(std, iqr / 1.34098) if iqr > 0 else std
    if scale <= 0:
        raise ValueError("Rg values are constant; no distribution to compare")
    return 0.9 * scale * n ** (-0.2), std


def grid_density(values, grid):
    """KDE density of values evaluated on a common grid, normalized to unit sum."""
    bw, std = silverman_bandwidth(values)
    density = gaussian_kde(values, bw_method=bw / std)(grid)
    total = density.sum() * (grid[1] - grid[0])
    return density / total, bw


def densify_pair(exp_draws, sim_trace, grid_points=501, max_draws=None, max_frames=None, seed=0):
    """Common-grid KDE densities for one experimental draw set and one trace.

    Returns (grid, density_exp, density_sim, bw_exp, bw_sim) with each density
    normalized so its trapezoid sum is one.
    """
    draws = subsample(np.asarray(exp_draws, float), max_draws, seed)
    trace = subsample(np.asarray(sim_trace, float), max_frames, seed + 1)
    bw_exp, _ = silverman_bandwidth(draws)
    bw_sim, _ = silverman_bandwidth(trace)
    pad = 3 * max(bw_exp, bw_sim)
    lo = min(draws.min(), trace.min()) - pad
    hi = max(draws.max(), trace.max()) + pad
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise ValueError("Rg distributions have no finite common support")
    grid = np.linspace(lo, hi, grid_points)
    density_exp, _ = grid_density(draws, grid)
    density_sim, _ = grid_density(trace, grid)
    return grid, density_exp, density_sim, bw_exp, bw_sim


def kl_divergence(p, q, grid, epsilon=1e-12):
    """KL(p || q) in nats for grid densities; q is eps-floored where zero.

    Grid cells with zero p contribute exactly zero (the 0 * log 0 limit).
    """
    q_safe = np.maximum(q, epsilon * max(1.0, float(q.max())))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(p > 0.0, p / q_safe, 1.0)
        term = np.where(p > 0.0, p * np.log(np.maximum(ratio, np.finfo(float).tiny)), 0.0)
    return float(np.sum((grid[1] - grid[0]) * term))


def js_divergence(p, q, grid):
    """Symmetric Jensen-Shannon divergence in nats (<= ln 2)."""
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m, grid) + 0.5 * kl_divergence(q, m, grid)


def rg_kl_comparison(exp_draws, sim_trace, grid_points=501, max_draws=None, max_frames=None, seed=0):
    """All Rg-distribution metrics for one pair, plus densities for plotting."""
    draws = subsample(np.asarray(exp_draws, float), max_draws, seed)
    trace = subsample(np.asarray(sim_trace, float), max_frames, seed + 1)
    grid, density_exp, density_sim, _, _ = densify_pair(
        draws, trace, grid_points=grid_points, max_draws=None, max_frames=None, seed=seed
    )
    p025, p050, p0975 = (float(value) for value in np.quantile(draws, [0.025, 0.5, 0.975]))
    s025, s050, s0975 = (float(value) for value in np.quantile(trace, [0.025, 0.5, 0.975]))
    metrics = {
        "n_exp_draws": int(len(draws)),
        "n_sim_frames": int(len(trace)),
        "exp_rg_median_nm": float(p050),
        "exp_rg_p025_nm": float(p025),
        "exp_rg_p975_nm": float(p0975),
        "sim_rg_median_nm": float(s050),
        "sim_rg_p025_nm": float(s025),
        "sim_rg_p975_nm": float(s0975),
        "kl_sim_to_exp": kl_divergence(density_sim, density_exp, grid),
        "kl_exp_to_sim": kl_divergence(density_exp, density_sim, grid),
        "js_divergence": js_divergence(density_exp, density_sim, grid),
        "rg_median_diff_nm": float(s050 - p050),
        "sim_fraction_in_exp_i95": float(np.mean((trace >= p025) & (trace <= p0975))),
        "exp_fraction_in_sim_i95": float(np.mean((draws >= s025) & (draws <= s0975))),
    }
    metrics["densities"] = (grid, density_exp, density_sim)
    return metrics
