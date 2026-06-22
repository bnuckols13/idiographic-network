"""
Network engine — the core.

Takes a node-by-time EMA matrix and estimates:
1. Temporal network: which nodes predict which other nodes at the next time point (VAR).
2. Contemporaneous network: which nodes co-occur at the same time point (partial correlations).
3. Centrality scores: how much each node influences the rest of the network.
4. Stability diagnostics: how trustworthy are these estimates?
5. Stationarity diagnostics: is the network still the same system?

Two regularization modes:
- "lasso": LASSO-penalized VAR + graphical-LASSO contemporaneous (default, sparser, more replicable).
- "none": unpenalized VAR + ridge-regularized partial correlations (original method).

This module is storage-agnostic. It operates on a NumPy matrix and returns a plain dict.
Callers are responsible for assembling that matrix from whatever store holds the EMA data.
"""

import numpy as np
from scipy import stats
from sklearn.linear_model import LassoCV
from sklearn.covariance import GraphicalLassoCV
from statsmodels.tsa.api import VAR

from .centrality import compute_centrality


class InsufficientDataError(Exception):
    """Raised when there are too few complete observations to fit a network."""


def compute_network(
    data: np.ndarray,
    node_keys: list[str],
    node_valences: dict[str, str] | None = None,
    min_observations: int = 21,
    regularization: str = "lasso",
    run_diagnostics: bool = True,
    standardize: bool = True,
) -> dict:
    """Compute a full idiographic network from an EMA time series.

    Args:
        data: (n_obs, n_vars) matrix, rows = time points (chronological), cols = nodes.
        node_keys: node identifiers in column order.
        node_valences: optional {node_key: 'positive' | 'negative' | 'ed_specific'},
                       used to identify protective nodes.
        min_observations: minimum complete observations required (default 21).
        regularization: "lasso" (default) or "none".
        run_diagnostics: if True, run stability + stationarity analysis.
        standardize: if True (default), z-score each column before fitting.

    Returns:
        A dict with keystone_node, centrality, temporal_edges, contemporaneous_edges,
        model_fit, diagnostics, and the regularization method used.
    """
    if node_valences is None:
        node_valences = {}

    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError("data must be a 2D (n_obs, n_vars) array")
    if data.shape[1] != len(node_keys):
        raise ValueError(
            f"data has {data.shape[1]} columns but {len(node_keys)} node_keys were given"
        )

    n_obs = data.shape[0]
    if n_obs < min_observations:
        raise InsufficientDataError(
            f"Need at least {min_observations} complete observations, got {n_obs}"
        )

    # Standardize (z-score). Constant columns collapse to zero rather than NaN.
    if standardize:
        data_z = stats.zscore(data, axis=0)
        data_z = np.nan_to_num(data_z, nan=0.0)
    else:
        data_z = data

    # Temporal network
    if regularization == "lasso":
        temporal_edges, model_fit = _fit_var_lasso(data_z, node_keys)
    else:
        temporal_edges, model_fit = _fit_var(data_z, node_keys)

    # Contemporaneous network
    if regularization == "lasso":
        contemporaneous_edges = _compute_contemporaneous_glasso(data_z, node_keys)
    else:
        contemporaneous_edges = _compute_contemporaneous(data_z, node_keys)

    model_fit["regularization"] = regularization

    # Centrality (with valence info for protective-node detection)
    centrality_data = compute_centrality(
        temporal_edges, contemporaneous_edges, node_keys, node_valences
    )

    keystone_key = centrality_data["ranking"][0]["node_key"] if centrality_data["ranking"] else None

    diagnostics = None
    if run_diagnostics:
        try:
            from .stability import run_stability_analysis
            from .stationarity import run_stationarity_analysis

            diagnostics = {
                "stability": run_stability_analysis(
                    data_z, node_keys, node_valences, n_bootstrap=500
                ),
                "stationarity": run_stationarity_analysis(data_z, node_keys),
            }
        except Exception as e:
            # Diagnostics should never block network computation.
            diagnostics = {"error": str(e)}

    return {
        "n_observations": n_obs,
        "keystone_node": keystone_key,
        "centrality": centrality_data,
        "temporal_edges": temporal_edges,
        "contemporaneous_edges": contemporaneous_edges,
        "model_fit": model_fit,
        "diagnostics": diagnostics,
        "regularization": regularization,
    }


def _fit_var(data: np.ndarray, node_keys: list[str]) -> tuple[list[dict], dict]:
    """Fit an unpenalized VAR model and extract directed temporal edges.

    Original method, kept for comparison against the LASSO path.
    """
    n_vars = data.shape[1]

    try:
        model = VAR(data)
        # Use BIC to select the optimal lag (max 3 for EMA data).
        lag_order = model.select_order(maxlags=min(3, len(data) // (n_vars * 3)))
        optimal_lag = max(1, lag_order.bic)
        fitted = model.fit(optimal_lag)
    except Exception:
        # Fallback: VAR(1) if selection fails.
        fitted = VAR(data).fit(1)
        optimal_lag = 1

    coef_matrix = fitted.coefs[0]  # shape: (n_vars, n_vars)

    edges = []
    threshold = 0.05
    for i in range(n_vars):
        for j in range(n_vars):
            weight = float(coef_matrix[i, j])
            if abs(weight) > threshold:
                edges.append({
                    "from": node_keys[j],
                    "to": node_keys[i],
                    "weight": round(weight, 4),
                    "lag": optimal_lag,
                    "type": "temporal",
                })

    model_fit = {
        "aic": float(fitted.aic),
        "bic": float(fitted.bic),
        "lag_order": optimal_lag,
        "n_vars": n_vars,
        "n_obs": int(data.shape[0]),
    }
    return edges, model_fit


def _fit_var_lasso(data: np.ndarray, node_keys: list[str]) -> tuple[list[dict], dict]:
    """LASSO-penalized VAR: fit each equation with LassoCV.

    Instead of fitting a full VAR and thresholding at 0.05, each node's temporal
    equation is fit with cross-validated LASSO. Edges that LASSO shrinks to zero
    are removed; surviving edges have empirical support for their inclusion. This
    produces sparser, more replicable networks than arbitrary thresholding.
    """
    n_obs, n_vars = data.shape

    # Lag-1 design: X = predictors at t-1, Y = outcomes at t.
    X = data[:-1]
    Y = data[1:]

    coef_matrix = np.zeros((n_vars, n_vars))
    fit_metrics = {"per_equation_alpha": {}}

    for i in range(n_vars):
        y = Y[:, i]
        if np.std(y) == 0:  # skip constant targets
            continue
        try:
            lasso = LassoCV(cv=min(5, max(2, n_obs // 10)), max_iter=5000)
            lasso.fit(X, y)
            coef_matrix[i, :] = lasso.coef_
            fit_metrics["per_equation_alpha"][node_keys[i]] = float(lasso.alpha_)
        except Exception:
            try:
                from numpy.linalg import lstsq
                coef, _, _, _ = lstsq(X, y, rcond=None)
                coef_matrix[i, :] = coef
            except Exception:
                pass

    # LASSO zeros are the threshold (no arbitrary cutoff).
    edges = []
    for i in range(n_vars):
        for j in range(n_vars):
            weight = float(coef_matrix[i, j])
            if abs(weight) > 1e-6:
                edges.append({
                    "from": node_keys[j],
                    "to": node_keys[i],
                    "weight": round(weight, 4),
                    "lag": 1,
                    "type": "temporal",
                })

    # Approximate model fit (no full VAR object, so compute manually).
    residuals = Y - X @ coef_matrix.T
    rss = float(np.sum(residuals ** 2))
    n_params = int(np.count_nonzero(coef_matrix))
    n = Y.shape[0]

    bic = n * np.log(rss / n + 1e-10) + n_params * np.log(n)
    aic = n * np.log(rss / n + 1e-10) + 2 * n_params

    model_fit = {
        "aic": round(float(aic), 2),
        "bic": round(float(bic), 2),
        "lag_order": 1,
        "n_vars": n_vars,
        "n_obs": n,
        "n_nonzero_edges": n_params,
        "per_equation_alpha": fit_metrics["per_equation_alpha"],
    }
    return edges, model_fit


def _compute_contemporaneous(data: np.ndarray, node_keys: list[str]) -> list[dict]:
    """Partial correlations via the precision matrix (inverse covariance), ridge-regularized."""
    n_vars = data.shape[1]

    try:
        cov_matrix = np.cov(data, rowvar=False)
        cov_matrix += np.eye(n_vars) * 0.01  # regularize to ensure invertibility
        precision = np.linalg.inv(cov_matrix)
        d = np.sqrt(np.diag(precision))
        partial_corr = -precision / np.outer(d, d)
        np.fill_diagonal(partial_corr, 1.0)
    except np.linalg.LinAlgError:
        partial_corr = np.corrcoef(data, rowvar=False)

    edges = []
    threshold = 0.05
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            weight = float(partial_corr[i, j])
            if abs(weight) > threshold:
                edges.append({
                    "from": node_keys[i],
                    "to": node_keys[j],
                    "weight": round(weight, 4),
                    "type": "contemporaneous",
                })
    return edges


def _compute_contemporaneous_glasso(data: np.ndarray, node_keys: list[str]) -> list[dict]:
    """Graphical LASSO for the contemporaneous network.

    Cross-validated graphical LASSO estimates a sparse precision matrix, which yields
    a sparse partial-correlation network. This is the field standard (Epskamp, Borsboom
    & Fried, 2018) and produces more replicable networks than ridge + arbitrary threshold.
    """
    try:
        glasso = GraphicalLassoCV(cv=min(5, max(2, data.shape[0] // 10)), max_iter=500)
        glasso.fit(data)
        precision = glasso.precision_
        d = np.sqrt(np.diag(precision))
        d = np.where(d == 0, 1e-10, d)
        partial_corr = -precision / np.outer(d, d)
        np.fill_diagonal(partial_corr, 1.0)
    except Exception:
        # Fall back to the ridge method (e.g., too few observations for glasso CV).
        return _compute_contemporaneous(data, node_keys)

    n_vars = data.shape[1]
    edges = []
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            weight = float(partial_corr[i, j])
            if abs(weight) > 1e-6:
                edges.append({
                    "from": node_keys[i],
                    "to": node_keys[j],
                    "weight": round(weight, 4),
                    "type": "contemporaneous",
                })
    return edges
