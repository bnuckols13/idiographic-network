"""
Network stability analysis.

Clinical question: "How much should I trust these centrality rankings?"

Implements:
1. Case-dropping bootstrap — CS-coefficients (Epskamp, Borsboom & Fried, 2018).
2. Edge-weight bootstrap — 95% CIs on each edge.
3. Confidence tier — plain-language translation for clinicians.

The CS-coefficient measures how stable centrality rankings remain as observations
are progressively removed. CS(cor=0.7) >= 0.5 means the ranking is interpretable.
"""

import numpy as np
from scipy import stats as sp_stats
from statsmodels.tsa.api import VAR

from .centrality import compute_centrality


def run_stability_analysis(
    data: np.ndarray,
    node_keys: list[str],
    node_valences: dict[str, str],
    n_bootstrap: int = 500,
    drop_proportions: list[float] | None = None,
) -> dict:
    """Full stability analysis on standardized time-series data.

    Args:
        data: (n_obs, n_vars) z-scored matrix, rows = time points, cols = nodes.
        node_keys: list of node key strings matching column order.
        node_valences: {node_key: valence} for protective-node detection.
        n_bootstrap: iterations for the edge-weight bootstrap (default 500).
        drop_proportions: fractions of data to drop for case-dropping (default 0.1 to 0.7).

    Returns:
        dict with cs_coefficients, edge_bootstrap, confidence_tier, confidence_summary.
    """
    if drop_proportions is None:
        drop_proportions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

    n_obs = data.shape[0]

    cs_results = _case_dropping_bootstrap(
        data, node_keys, node_valences, drop_proportions, n_bootstrap=200
    )
    edge_boot = _edge_weight_bootstrap(data, node_keys, n_bootstrap=n_bootstrap)

    cs_out = cs_results.get("out_strength_cs", 0)
    tier, summary = _confidence_tier(cs_out, n_obs)

    return {
        "cs_coefficients": cs_results,
        "edge_bootstrap": edge_boot,
        "confidence_tier": tier,
        "confidence_summary": summary,
        "n_observations": n_obs,
        "n_bootstrap": n_bootstrap,
    }


def _case_dropping_bootstrap(
    data: np.ndarray,
    node_keys: list[str],
    node_valences: dict[str, str],
    drop_proportions: list[float],
    n_bootstrap: int = 200,
) -> dict:
    """Progressively drop observations, refit VAR, and check whether centrality order holds.

    For each drop proportion, resample n_bootstrap times, compute centrality,
    then correlate with the original full-data centrality ranking. The CS-coefficient
    is the maximum drop proportion at which the average correlation stays >= 0.7.
    """
    n_obs, n_vars = data.shape

    orig_temporal, _ = _fit_var_simple(data, node_keys)
    orig_contemp = _compute_contemp_simple(data, node_keys)
    orig_centrality = compute_centrality(orig_temporal, orig_contemp, node_keys, node_valences)

    orig_out = {r["node_key"]: r["out_strength"] for r in orig_centrality["ranking"]}
    orig_in = {r["node_key"]: r["in_strength"] for r in orig_centrality["ranking"]}
    orig_out_vec = np.array([orig_out[k] for k in node_keys])
    orig_in_vec = np.array([orig_in[k] for k in node_keys])

    out_corrs_by_drop = {}
    in_corrs_by_drop = {}

    for prop in drop_proportions:
        keep_n = max(n_vars + 2, int(n_obs * (1 - prop)))  # need at least n_vars+2 for VAR
        if keep_n >= n_obs:
            continue

        out_corrs = []
        in_corrs = []

        for _ in range(n_bootstrap):
            # Sample a contiguous block to preserve temporal ordering
            start = np.random.randint(0, n_obs - keep_n + 1)
            subset = data[start : start + keep_n]

            try:
                temp_edges, _ = _fit_var_simple(subset, node_keys)
                contemp_edges = _compute_contemp_simple(subset, node_keys)
                cent = compute_centrality(temp_edges, contemp_edges, node_keys, node_valences)

                boot_out = {r["node_key"]: r["out_strength"] for r in cent["ranking"]}
                boot_in = {r["node_key"]: r["in_strength"] for r in cent["ranking"]}

                boot_out_vec = np.array([boot_out[k] for k in node_keys])
                boot_in_vec = np.array([boot_in[k] for k in node_keys])

                if np.std(boot_out_vec) > 0 and np.std(orig_out_vec) > 0:
                    r_out, _ = sp_stats.spearmanr(orig_out_vec, boot_out_vec)
                    out_corrs.append(r_out)
                if np.std(boot_in_vec) > 0 and np.std(orig_in_vec) > 0:
                    r_in, _ = sp_stats.spearmanr(orig_in_vec, boot_in_vec)
                    in_corrs.append(r_in)
            except Exception:
                continue

        if out_corrs:
            out_corrs_by_drop[prop] = float(np.mean(out_corrs))
        if in_corrs:
            in_corrs_by_drop[prop] = float(np.mean(in_corrs))

    cs_out = _compute_cs(out_corrs_by_drop, threshold=0.7)
    cs_in = _compute_cs(in_corrs_by_drop, threshold=0.7)

    return {
        "out_strength_cs": round(cs_out, 3),
        "in_strength_cs": round(cs_in, 3),
        "out_strength_by_drop": {str(k): round(v, 3) for k, v in out_corrs_by_drop.items()},
        "in_strength_by_drop": {str(k): round(v, 3) for k, v in in_corrs_by_drop.items()},
    }


def _edge_weight_bootstrap(
    data: np.ndarray,
    node_keys: list[str],
    n_bootstrap: int = 500,
) -> dict:
    """Resample with replacement, refit VAR, and collect edge weights.

    Reports 95% CIs and significance for each edge.
    """
    n_obs = data.shape[0]
    edge_samples: dict[tuple[str, str], list[float]] = {}

    for _ in range(n_bootstrap):
        # Block bootstrap: resample contiguous blocks to preserve some temporal structure
        block_size = max(3, n_obs // 10)
        n_blocks = (n_obs + block_size - 1) // block_size
        indices = []
        for _ in range(n_blocks):
            start = np.random.randint(0, max(1, n_obs - block_size + 1))
            indices.extend(range(start, min(start + block_size, n_obs)))
        indices = indices[:n_obs]
        boot_data = data[indices]

        try:
            edges, _ = _fit_var_simple(boot_data, node_keys)
            edge_weights = {(e["from"], e["to"]): e["weight"] for e in edges}
            for ki in node_keys:
                for kj in node_keys:
                    if ki == kj:
                        continue
                    key = (ki, kj)
                    if key not in edge_samples:
                        edge_samples[key] = []
                    edge_samples[key].append(edge_weights.get(key, 0.0))
        except Exception:
            continue

    edge_cis = []
    for (from_key, to_key), weights in edge_samples.items():
        if len(weights) < 50:
            continue
        arr = np.array(weights)
        ci_lower = float(np.percentile(arr, 2.5))
        ci_upper = float(np.percentile(arr, 97.5))
        mean_weight = float(np.mean(arr))
        # Edge is significant if its CI does not span zero
        significant = (ci_lower > 0 and ci_upper > 0) or (ci_lower < 0 and ci_upper < 0)

        edge_cis.append({
            "from": from_key,
            "to": to_key,
            "mean_weight": round(mean_weight, 4),
            "ci_lower": round(ci_lower, 4),
            "ci_upper": round(ci_upper, 4),
            "significant": significant,
            "n_samples": len(weights),
        })

    edge_cis.sort(key=lambda e: abs(e["mean_weight"]), reverse=True)

    return {
        "edges": edge_cis,
        "n_significant": sum(1 for e in edge_cis if e["significant"]),
        "n_total": len(edge_cis),
    }


def _compute_cs(corrs_by_drop: dict[float, float], threshold: float = 0.7) -> float:
    """CS-coefficient: maximum drop proportion where avg correlation >= threshold.

    Returns 0 if no drop proportion meets the threshold.
    """
    cs = 0.0
    for prop in sorted(corrs_by_drop.keys()):
        if corrs_by_drop[prop] >= threshold:
            cs = prop
        else:
            break
    return cs


def _confidence_tier(cs_out: float, n_obs: int) -> tuple[str, str]:
    """Translate the CS-coefficient into clinically actionable language."""
    if cs_out >= 0.5:
        tier = "high"
        summary = (
            "Network structure is stable. Centrality rankings are reliable "
            "for guiding intervention targeting."
        )
    elif cs_out >= 0.25:
        tier = "moderate"
        summary = (
            "Network is partially stable. Keystone identification is tentative — "
            "consider exploring broadly rather than targeting a single node."
        )
    else:
        tier = "low"
        summary = (
            "Insufficient data for reliable network structure. "
            "Interpret with caution — do not target based on centrality alone."
        )

    if n_obs < 50:
        summary += (
            f" Note: {n_obs} observations is below the recommended minimum of 50 "
            "for stable VAR estimates."
        )

    return tier, summary


def _fit_var_simple(data: np.ndarray, node_keys: list[str]) -> tuple[list[dict], dict]:
    """Simplified VAR fit for bootstrap iterations. Mirrors network._fit_var."""
    n_vars = data.shape[1]
    try:
        model = VAR(data)
        fitted = model.fit(1)  # Always VAR(1) for bootstrap consistency
    except Exception:
        raise ValueError("VAR fit failed")

    coef_matrix = fitted.coefs[0]
    edges = []
    for i in range(n_vars):
        for j in range(n_vars):
            weight = float(coef_matrix[i, j])
            if abs(weight) > 0.01:  # low threshold for bootstrap — let CI determine significance
                edges.append({
                    "from": node_keys[j],
                    "to": node_keys[i],
                    "weight": round(weight, 4),
                    "lag": 1,
                    "type": "temporal",
                })

    model_fit = {
        "aic": float(fitted.aic),
        "bic": float(fitted.bic),
        "lag_order": 1,
        "n_vars": n_vars,
        "n_obs": int(data.shape[0]),
    }
    return edges, model_fit


def _compute_contemp_simple(data: np.ndarray, node_keys: list[str]) -> list[dict]:
    """Simplified contemporaneous network for bootstrap iterations."""
    n_vars = data.shape[1]
    try:
        cov_matrix = np.cov(data, rowvar=False)
        cov_matrix += np.eye(n_vars) * 0.01
        precision = np.linalg.inv(cov_matrix)
        d = np.sqrt(np.diag(precision))
        partial_corr = -precision / np.outer(d, d)
        np.fill_diagonal(partial_corr, 1.0)
    except np.linalg.LinAlgError:
        partial_corr = np.corrcoef(data, rowvar=False)

    edges = []
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            weight = float(partial_corr[i, j])
            if abs(weight) > 0.01:
                edges.append({
                    "from": node_keys[i],
                    "to": node_keys[j],
                    "weight": round(weight, 4),
                    "type": "contemporaneous",
                })
    return edges
