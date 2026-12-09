"""First-order Guinier radius-of-gyration estimates from a GP predictive marginal.

Complements the moment-based Rg (Rg^2 = M2/(2M0) from the P(r) posterior, rg_kl /
saxs_gp_fit) with the low-q route: fit

    I(q) = A * exp(-Rg^2 q^2 / 3) + B

to the GP predictive mean on a low-q window, weighted by the GP predictive
covariance (so hyperparameter and latent uncertainty both enter), and propagate
the fit uncertainty to Rg with the delta method. Returns point estimate, SD,
and 95% interval in nm, plus the draws of the approximating Gaussian for use in
distribution-level comparisons (KDE/KL) against simulation Rg traces.

q is 1/A, so Rg^2 is fitted in A^2 and converted to nm.
"""

import numpy as np
from scipy import linalg, stats
from scipy.optimize import least_squares


def _window(q, q_max, max_points=25):
    keep = q <= q_max
    index = np.nonzero(keep)[0]
    if len(index) < 4:
        return None
    if len(index) > max_points:
        index = np.unique(np.round(np.linspace(index[0], index[-1], max_points)).astype(int))
    return index


def guinier_fit(q, mean, cov, q_max, max_points=25):
    """WLS Guinier fit to (mean, cov) on q <= q_max; first-order error propagation.

    Returns a dict with Rg_nm, Rg_sd_nm, interval_95_nm plus I0_au, background_au,
    q_max, n_points, chi2_reduced, and parameter covariance (lg-space-safe).
    Raises ValueError when the window is too short or the fit is unusable.
    """
    q = np.asarray(q, float)
    mean = np.asarray(mean, float)
    cov = np.asarray(cov, float)
    index = _window(q, q_max, max_points)
    if index is None:
        raise ValueError(f"fewer than 4 points with q <= {q_max}")
    qw, y, C = q[index], mean[index], cov[np.ix_(index, index)]
    C = np.atleast_2d(C)
    try:
        L = linalg.cholesky(C + np.eye(len(y)) * 1e-12 * max(C.max(), np.finfo(float).tiny), lower=True)
    except linalg.LinAlgError:
        C = np.diag(np.maximum(np.diag(C), np.finfo(float).tiny))
        L = np.sqrt(np.diag(C))
        L = np.diag(L)

    i0 = y[0] if len(y) and y[0] > 0 else y.max()

    diag_sd = np.sqrt(np.maximum(np.diag(C), np.finfo(float).tiny))

    def residual(p):
        A, B, rg2_A2 = p
        model = A * np.exp(-rg2_A2 * qw**2 / 3.0) + B
        try:
            return linalg.solve_triangular(L, y - model, lower=True)
        except Exception:
            return (y - model) / diag_sd

    starts = []
    for A0 in (0.5 * i0, 1.0 * i0, 1.5 * i0):
        for B0 in (0.0, 0.1 * i0, 0.3 * i0, 0.5 * i0):
            for rg2 in (0.5, 2.0, 9.0, 40.0, 120.0):
                starts.append([A0, B0, rg2])
    best, best_cost = None, np.inf
    for x0 in starts:
        try:
            fit = least_squares(
                residual,
                x0=x0,
                bounds=([0.0, -0.5 * i0, 0.05], [20.0 * i0, 1.0 * i0, 40000.0]),
                method="trf",
                x_scale="jac",
                max_nfev=200,
            )
        except Exception:
            continue
        if fit.success and fit.cost < best_cost:
            best_cost, best = fit.cost, fit
    if best is None or not np.isfinite(best.x).all():
        raise ValueError("Guinier fit failed to converge")

    A, B, rg2_A2 = best.x
    if rg2_A2 <= 0:
        raise ValueError("fitted Rg^2 is non-positive")
    # Covariance of the parameters from the (whitened) Jacobian.
    jac = best.jac
    try:
        JtJ_inv = np.linalg.inv(jac.T @ jac)
    except np.linalg.LinAlgError:
        JtJ_inv = None
    rg2_var = float(JtJ_inv[2, 2]) if JtJ_inv is not None else np.nan
    rg = np.sqrt(rg2_A2 / 100.0)  # A -> nm
    rg_sd = np.sqrt(max(rg2_var, 0.0)) / (2.0 * np.sqrt(rg2_A2)) / 10.0
    z = stats.norm.ppf(0.975)
    n = len(index)
    chi2_red = float(2 * best.cost / (n - 3))
    return {
        "Rg_nm": float(rg),
        "Rg_sd_nm": float(rg_sd),
        "interval_95_nm": [max(0.0, rg - z * rg_sd), rg + z * rg_sd],
        "I0_au": float(A + B),
        "background_au": float(B),
        "background_fraction": float(B / (A + B)) if A + B > 0 else 0.0,
        "q_max": float(q_max),
        "q_min": float(qw[0]),
        "n_points": int(n),
        "chi2_reduced": chi2_red,
        "param_mean": [float(A), float(B), float(rg2_A2)],
        "param_cov": JtJ_inv,
    }


def _sinc_operator(q, r):
    """q-grid -> r-grid sinc transform with trapezoid integration weights."""
    weights = np.full(len(r), r[1])
    weights[[0, -1]] *= 0.5
    return np.sinc(np.outer(q, r) / np.pi) * weights[None, :]


def lowq_curve_samples(r, q, y, chain, q_max, per_draw=2, subsample=400, seed=0, *, subtract_background=False):
    """Posterior-predictive intensity curves in the low-q window.

    chain: (N, 6) physical hyperparameter draws [amplitude a.u./A, ell A, r0 A,
    R A, noise a.u., background a.u.]. For each (subsampled) draw the conditionally
    exact Gaussian GP posterior is evaluated on the full data, and per_draw
    predictive samples of the curve on q <= q_max are drawn. Returns
    (curves (n_curves, n_window), window_index).
    """
    rng = np.random.default_rng(seed)
    chain = np.asarray(chain, float)
    if chain.ndim != 2:
        chain = chain.reshape(-1, chain.shape[-1])
    if chain.shape[1] not in (5, 6):
        raise ValueError(f"unexpected hyperparameter chain arity {chain.shape[1]}")
    has_background = chain.shape[1] == 6
    idx = np.sort(rng.choice(len(chain), size=min(subsample, len(chain)), replace=False))
    window = np.nonzero(q <= q_max)[0]
    if len(window) < 4:
        raise ValueError(f"fewer than 4 points with q <= {q_max}")
    H = _sinc_operator(q, r)
    H_win = H[window]
    distance2 = (r[:, None] - r[None, :]) ** 2
    eye_q = np.eye(len(q))
    curves = []
    for i in idx:
        values = chain[i]
        if has_background:
            amplitude, ell, r0, R, noise, background = (float(value) for value in values)
        else:  # older 5-parameter chains carry no background
            amplitude, ell, r0, R, noise = (float(value) for value in values)
            background = 0.0
        if ell <= 0 or r0 <= 0 or R <= 0 or noise <= 0:
            continue
        w = amplitude * (-np.expm1(-((r / r0) ** 2))) * np.exp(-((r / R) ** 2))
        K = (w[:, None] * w[None, :]) * np.exp(-distance2 / (2.0 * ell * ell))
        cross = K @ H.T
        C = H @ cross + (noise * noise + 1e-12) * eye_q
        C = (C + C.T) / 2
        try:
            factor = linalg.cho_factor(C, lower=True)
        except linalg.LinAlgError:
            continue
        alpha = linalg.cho_solve(factor, y - background)
        mean_r = cross @ alpha
        U = H_win @ cross
        S = H_win @ K @ H_win.T - U @ linalg.cho_solve(factor, U.T)
        S = (S + S.T) / 2
        # S is PSD analytically but is a difference of two large terms, so its
        # smallest eigenvalues sit at ~1e-10 relative; clip at 1e-9 relative.
        jitter = 1e-9 * max(float(S.diagonal().max()), np.finfo(float).tiny)
        try:
            L = linalg.cholesky(S + eye_q[: len(window), : len(window)] * jitter, lower=True)
        except linalg.LinAlgError:
            continue
        mean_curve = H_win @ mean_r
        if not subtract_background:
            mean_curve += background
        unit = rng.standard_normal((per_draw, len(window)))
        curves.append(mean_curve[None, :] + unit @ L.T)
    if not curves:
        raise ValueError("no usable hyperparameter draws")
    return np.vstack(curves), window


def fast_guinier(curve, q_window, p0):
    """Single-start Guinier Rg (nm) for one sampled curve; nan when unusable."""
    A0, B0, rg2_A2 = p0
    A0 = max(float(curve[0]), float(np.max(curve)) * 1e-3, 1e-6)
    B0 = max(B0, -0.5 * A0)

    def residual(p):
        A, B, rg2 = p
        return A * np.exp(-rg2 * q_window**2 / 3.0) + B - curve

    fit = least_squares(
        residual,
        x0=[A0, B0, rg2_A2],
        bounds=(
            [0.0, -0.5 * float(np.max(curve)) if float(np.max(curve)) > 0 else -np.inf, 1e-3],
            [np.inf, float(np.max(curve)) if np.max(curve) > 0 else np.inf, 4e4],
        ),
        method="trf",
        x_scale="jac",
        max_nfev=50,
    )
    rg2 = fit.x[2]
    if not fit.success or not np.isfinite(rg2) or rg2 <= 5.0:  # Rg below 0.7 nm is unphysical here
        return np.nan
    return float(np.sqrt(rg2) / 10.0)


def fixed_zero_guinier(curve, q, reference_rg_nm):
    """Fit the Guinier amplitude and radius after background subtraction."""
    q2 = q**2 / 3

    def residual(parameter):
        shape = np.exp(-parameter[0] * q2)
        amplitude = max(0, curve @ shape / (shape @ shape))
        return amplitude * shape - curve

    fit = least_squares(residual, [(10 * reference_rg_nm) ** 2], bounds=(0, 4e4))
    return np.sqrt(fit.x[0]) / 10 if fit.success and not np.any(fit.active_mask) else np.nan


def posterior_guinier_draws(fit_dir, q_max=0.12, subsample=400, per_draw=2, seed=0, use_cache=True):
    """Rg distribution from posterior-predictive Guinier fits of cached GP fits.

    Reads the hyperparameter chain (saxs_gp_hyperparameters.npz), the r grid
    (saxs_gp_covariance.npz) and the data/mean (saxs_gp_intensity.csv), samples
    the GP's low-q (< q_max) predictive curve over the hyperparameter posterior,
    and fits a Guinier Rg to every curve sample. Results are cached next to the
    fit as saxs_gp_guinier_draws.npz. Returns (rg_draws_nm, info).
    """
    import json
    import os

    cache_path = os.path.join(fit_dir, "saxs_gp_guinier_draws.npz")
    if use_cache and os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=False)
        if float(cached["q_max"]) == float(q_max):
            drawn = np.asarray(cached["rg_nm"])
            info = json.loads(str(cached["info"]))
            info["from_cache"] = True
            return drawn, info

    fit = np.genfromtxt(os.path.join(fit_dir, "saxs_gp_intensity.csv"), delimiter=",", names=True)
    hyper = np.load(os.path.join(fit_dir, "saxs_gp_hyperparameters.npz"))
    cov_npz = np.load(os.path.join(fit_dir, "saxs_gp_covariance.npz"))
    q, y = fit["q_per_A"], fit["noisy_I"]
    if not np.isfinite(y).all():
        keep = np.isfinite(y)
        q, y = q[keep], y[keep]
    r = cov_npz["r_A"]
    chain = np.asarray(hyper["chain"], float)

    point = None
    try:
        point = guinier_fit(q, fit["I_mean"], np.diag(np.maximum(fit["I_predictive_sd"] ** 2, 1e-12)), q_max)
    except Exception:
        pass
    p0 = tuple(point["param_mean"]) if point else (float(np.max(y)), 0.0, 100.0)

    curves, window = lowq_curve_samples(r, q, y, chain, q_max, per_draw=per_draw, subsample=subsample, seed=seed)
    q_window = q[window]
    rg = np.array([fast_guinier(curves[i], q_window, p0) for i in range(len(curves))])
    valid = np.isfinite(rg) & (rg >= 0.3) & (rg <= 30.0)
    info = {
        "q_max": float(q_max),
        "q_min": float(q_window[0]),
        "n_window_points": int(len(window)),
        "n_curve_samples": int(len(rg)),
        "n_hyperparameter_draws": int(np.count_nonzero(valid | np.isfinite(rg))),
        "valid_fraction": float(np.mean(valid)) if len(rg) else 0.0,
        "seed": int(seed),
        "method": "Posterior-predictive low-q curve samples from the sinc-transform GP; per-curve Guinier fit",
    }
    np.savez_compressed(
        cache_path, rg_nm=np.sort(rg[valid]), valid=valid, q_max=np.array(q_max), info=np.array(json.dumps(info))
    )
    return np.sort(rg[valid]), info


def guinier(q, predicted, cov_q, q_max, **kwargs):
    """Interface used by fairmd.idp.saxs_gp_fit._plot_fit: (result, extras)."""
    result = guinier_fit(q, predicted, cov_q, q_max, **kwargs)
    return (result, {"note": "first-order Guinier UQ on the GP predictive marginal"})


def guinier_draws(q, mean, cov, q_max, n_samples=10000, seed=0, **kwargs):
    """Gaussian-approximation draws of Rg (nm) from the Guinier fit covariance."""
    result = guinier_fit(q, mean, cov, q_max, **kwargs)
    cov_p = result["param_cov"]
    if cov_p is None:
        draws = np.full(n_samples, result["Rg_nm"])
        return draws, result
    cov_p = (cov_p + cov_p.T) / 2 + np.eye(3) * 1e-12
    samples = np.random.default_rng(seed).multivariate_normal(result["param_mean"], cov_p, size=n_samples)
    rg2 = np.clip(samples[:, 2], 1e-3, None)
    draws = np.sqrt(rg2 / 100.0)
    return draws, result
