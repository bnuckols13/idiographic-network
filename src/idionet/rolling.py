"""
Rolling-window VAR and time-varying network analysis.

Clinical question: "Is the network changing in response to treatment?"

Instead of computing a single static network from all observations, this module
computes networks on overlapping sliding windows, revealing how network structure
evolves over time. This answers the process-based-therapy question directly: are the
maintaining processes reorganizing?

Implements:
1. Rolling-window VAR — a fixed-width window slides across the time series.
2. Keystone trajectory — tracks which node is the keystone at each window.
3. Edge / node evolution — tracks how influence changes over time.
4. Network density trajectory — total edge weight over time (network "tightness").
5. Change-point detection — identifies when the network structure shifts significantly.
6. TV-VAR approximation — kernel-weighted local VAR for smooth coefficient evolution.
"""

import numpy as np
from scipy import stats as sp_stats
from scipy.spatial.distance import cosine
from statsmodels.tsa.api import VAR

from .centrality import compute_centrality


def compute_rolling_networks(
    data: np.ndarray,
    node_keys: list[str],
    node_valences: dict[str, str],
    window_size: int = 21,
    step_size: int = 1,
    timestamps: list[str] | None = None,
) -> dict:
    """Compute VAR networks on a sliding window across the time series.

    Args:
        data: (n_obs, n_vars) z-scored matrix.
        node_keys: node key strings matching column order.
        node_valences: {node_key: valence} for protective-node detection.
        window_size: observations per window (default 21 = 7 days at 3/day).
        step_size: observations to advance per step (default 1).
        timestamps: optional ISO timestamps for each observation.

    Returns:
        dict with windows, keystone_trajectory, edge_evolution, density_trajectory,
        change_points.
    """
    n_obs, n_vars = data.shape

    if n_obs < window_size + 5:
        return {
            "error": f"Need at least {window_size + 5} observations for rolling analysis, got {n_obs}",
            "windows": [],
        }

    windows = []
    keystone_trajectory = []
    density_trajectory = []
    centrality_snapshots = []  # for change detection

    for start in range(0, n_obs - window_size + 1, step_size):
        end = start + window_size
        window_data = data[start:end]

        try:
            temporal_edges, model_fit = _fit_window_var(window_data, node_keys)
            contemporaneous_edges = _compute_window_contemp(window_data, node_keys)
            centrality = compute_centrality(
                temporal_edges, contemporaneous_edges, node_keys, node_valences
            )

            keystone = centrality["ranking"][0]["node_key"]
            keystone_strength = centrality["ranking"][0]["out_strength"]

            inter_edges = [e for e in temporal_edges if e["from"] != e["to"]]
            density = sum(abs(e["weight"]) for e in inter_edges)

            out_vec = np.array([
                next((r["out_strength"] for r in centrality["ranking"] if r["node_key"] == k), 0)
                for k in node_keys
            ])

            window_info = {
                "window_start": start,
                "window_end": end - 1,
                "window_start_ts": timestamps[start] if timestamps and start < len(timestamps) else None,
                "window_end_ts": timestamps[end - 1] if timestamps and end - 1 < len(timestamps) else None,
                "keystone": keystone,
                "keystone_strength": round(keystone_strength, 4),
                "density": round(density, 4),
                "n_edges": len(inter_edges),
                "model_fit": {
                    "bic": model_fit.get("bic"),
                    "n_obs": window_size,
                },
                "centrality_ranking": [
                    {"node_key": r["node_key"], "out_strength": r["out_strength"]}
                    for r in centrality["ranking"]
                ],
                "protective_nodes": centrality.get("protective_nodes", []),
            }

            windows.append(window_info)
            keystone_trajectory.append({
                "window_midpoint": start + window_size // 2,
                "window_midpoint_ts": (
                    timestamps[start + window_size // 2]
                    if timestamps and start + window_size // 2 < len(timestamps)
                    else None
                ),
                "keystone": keystone,
                "strength": round(keystone_strength, 4),
            })
            density_trajectory.append({
                "window_midpoint": start + window_size // 2,
                "density": round(density, 4),
            })
            centrality_snapshots.append(out_vec)

        except Exception:
            continue  # skip windows that fail to fit

    if len(windows) < 2:
        return {
            "windows": windows,
            "keystone_trajectory": keystone_trajectory,
            "density_trajectory": density_trajectory,
            "edge_evolution": {},
            "change_points": [],
            "summary": "Insufficient successful windows for dynamic analysis.",
        }

    keystone_shifts = _detect_keystone_shifts(keystone_trajectory)
    change_points = _detect_change_points(centrality_snapshots, keystone_trajectory)
    edge_evolution = _compute_edge_evolution(windows, node_keys)

    densities = [d["density"] for d in density_trajectory]
    if len(densities) >= 3:
        x = np.arange(len(densities))
        slope, _, r_value, _, _ = sp_stats.linregress(x, densities)
        density_trend = {
            "slope": round(float(slope), 4),
            "r_squared": round(float(r_value ** 2), 4),
            "direction": "loosening" if slope < -0.01 else "tightening" if slope > 0.01 else "stable",
        }
    else:
        density_trend = {"slope": 0, "r_squared": 0, "direction": "insufficient_data"}

    summary = _generate_clinical_summary(
        keystone_shifts, change_points, density_trend, len(windows)
    )

    return {
        "windows": windows,
        "keystone_trajectory": keystone_trajectory,
        "keystone_shifts": keystone_shifts,
        "density_trajectory": density_trajectory,
        "density_trend": density_trend,
        "edge_evolution": edge_evolution,
        "change_points": change_points,
        "summary": summary,
        "params": {
            "window_size": window_size,
            "step_size": step_size,
            "n_windows": len(windows),
            "n_observations": n_obs,
        },
    }


def compute_tvvar(
    data: np.ndarray,
    node_keys: list[str],
    node_valences: dict[str, str],
    bandwidth: float | None = None,
    n_timepoints: int = 20,
    timestamps: list[str] | None = None,
) -> dict:
    """Time-varying VAR approximation using kernel-weighted local regression.

    At each evaluation point t, fits a VAR where observations are weighted by a
    Gaussian kernel centered at t. Observations near t contribute more; distant
    observations contribute less. This produces smooth coefficient evolution
    without the jumpiness of rolling windows (Bringmann et al., 2017, simplified).

    Args:
        data: (n_obs, n_vars) z-scored matrix.
        node_keys: node key strings.
        node_valences: for protective-node detection.
        bandwidth: kernel bandwidth (default: auto-select from n_obs).
        n_timepoints: number of evaluation points across the series.
        timestamps: optional ISO timestamps.

    Returns:
        dict with timepoints, keystone_trajectory, density_trajectory, node_evolution.
    """
    n_obs, n_vars = data.shape

    if n_obs < 30:
        return {"error": f"Need at least 30 observations for TV-VAR, got {n_obs}"}

    if bandwidth is None:
        bandwidth = max(n_obs * 0.15, 10)

    margin = max(int(bandwidth * 0.5), 5)
    eval_points = np.linspace(margin, n_obs - margin - 1, n_timepoints).astype(int)
    eval_points = np.unique(eval_points)

    X = data[:-1]  # t-1
    Y = data[1:]   # t

    timepoints = []

    for t in eval_points:
        distances = np.arange(len(X)) - (t - 1)  # -1 because X is shifted
        weights = np.exp(-0.5 * (distances / bandwidth) ** 2)
        weights /= weights.sum()

        W = np.diag(np.sqrt(weights))
        XW = W @ X
        coef_matrix = np.zeros((n_vars, n_vars))

        for i in range(n_vars):
            YW = W @ Y[:, i]
            try:
                coef, _, _, _ = np.linalg.lstsq(XW, YW, rcond=None)
                coef_matrix[i, :] = coef
            except Exception:
                pass

        temporal_edges = []
        for i in range(n_vars):
            for j in range(n_vars):
                weight = float(coef_matrix[i, j])
                if abs(weight) > 0.03:
                    temporal_edges.append({
                        "from": node_keys[j],
                        "to": node_keys[i],
                        "weight": round(weight, 4),
                        "lag": 1,
                        "type": "temporal",
                    })

        centrality = compute_centrality(temporal_edges, [], node_keys, node_valences)

        keystone = centrality["ranking"][0]["node_key"]
        keystone_strength = centrality["ranking"][0]["out_strength"]

        inter_edges = [e for e in temporal_edges if e["from"] != e["to"]]
        density = sum(abs(e["weight"]) for e in inter_edges)

        timepoints.append({
            "t": int(t),
            "timestamp": timestamps[t] if timestamps and t < len(timestamps) else None,
            "keystone": keystone,
            "keystone_strength": round(keystone_strength, 4),
            "density": round(density, 4),
            "centrality_ranking": [
                {"node_key": r["node_key"], "out_strength": r["out_strength"]}
                for r in centrality["ranking"]
            ],
            "top_edges": sorted(
                [{"from": e["from"], "to": e["to"], "weight": e["weight"]} for e in inter_edges],
                key=lambda e: abs(e["weight"]),
                reverse=True,
            )[:5],
        })

    keystone_trajectory = [
        {"t": tp["t"], "timestamp": tp["timestamp"], "keystone": tp["keystone"], "strength": tp["keystone_strength"]}
        for tp in timepoints
    ]
    density_trajectory = [
        {"t": tp["t"], "density": tp["density"]}
        for tp in timepoints
    ]

    node_evolution = {key: [] for key in node_keys}
    for tp in timepoints:
        for r in tp["centrality_ranking"]:
            node_evolution[r["node_key"]].append({
                "t": tp["t"],
                "out_strength": r["out_strength"],
            })

    return {
        "timepoints": timepoints,
        "keystone_trajectory": keystone_trajectory,
        "density_trajectory": density_trajectory,
        "node_evolution": node_evolution,
        "params": {
            "bandwidth": round(bandwidth, 2),
            "n_timepoints": len(eval_points),
            "n_observations": n_obs,
        },
    }


def _fit_window_var(data: np.ndarray, node_keys: list[str]) -> tuple[list[dict], dict]:
    """VAR(1) fit for a single window."""
    n_vars = data.shape[1]
    model = VAR(data)
    fitted = model.fit(1)
    coef_matrix = fitted.coefs[0]

    edges = []
    for i in range(n_vars):
        for j in range(n_vars):
            weight = float(coef_matrix[i, j])
            if abs(weight) > 0.03:
                edges.append({
                    "from": node_keys[j],
                    "to": node_keys[i],
                    "weight": round(weight, 4),
                    "lag": 1,
                    "type": "temporal",
                })

    model_fit = {
        "bic": float(fitted.bic),
        "n_obs": int(data.shape[0]),
    }
    return edges, model_fit


def _compute_window_contemp(data: np.ndarray, node_keys: list[str]) -> list[dict]:
    """Quick contemporaneous network for a window."""
    n_vars = data.shape[1]
    try:
        cov = np.cov(data, rowvar=False)
        cov += np.eye(n_vars) * 0.01
        precision = np.linalg.inv(cov)
        d = np.sqrt(np.diag(precision))
        pc = -precision / np.outer(d, d)
        np.fill_diagonal(pc, 1.0)
    except Exception:
        return []

    edges = []
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            w = float(pc[i, j])
            if abs(w) > 0.05:
                edges.append({"from": node_keys[i], "to": node_keys[j], "weight": round(w, 4), "type": "contemporaneous"})
    return edges


def _detect_keystone_shifts(trajectory: list[dict]) -> list[dict]:
    """Identify when the keystone node changes."""
    shifts = []
    for i in range(1, len(trajectory)):
        prev = trajectory[i - 1]
        curr = trajectory[i]
        if prev["keystone"] != curr["keystone"]:
            shifts.append({
                "window_midpoint": curr["window_midpoint"],
                "window_midpoint_ts": curr.get("window_midpoint_ts"),
                "from_keystone": prev["keystone"],
                "to_keystone": curr["keystone"],
                "new_strength": curr["strength"],
            })
    return shifts


def _detect_change_points(
    centrality_snapshots: list[np.ndarray],
    trajectory: list[dict],
    threshold: float = 0.3,
) -> list[dict]:
    """Detect structural change points via cosine distance between consecutive
    centrality vectors. A high cosine distance means the relative importance of
    nodes shifted significantly.
    """
    if len(centrality_snapshots) < 2:
        return []

    distances = []
    for i in range(1, len(centrality_snapshots)):
        v1 = centrality_snapshots[i - 1]
        v2 = centrality_snapshots[i]
        if np.allclose(v1, 0) or np.allclose(v2, 0):
            dist = 0.0
        else:
            dist = float(cosine(v1, v2))
        distances.append(dist)

    change_points = []
    for i, dist in enumerate(distances):
        if dist > threshold:
            change_points.append({
                "window_midpoint": trajectory[i + 1]["window_midpoint"] if i + 1 < len(trajectory) else None,
                "window_midpoint_ts": trajectory[i + 1].get("window_midpoint_ts") if i + 1 < len(trajectory) else None,
                "cosine_distance": round(dist, 4),
                "severity": "major" if dist > 0.5 else "moderate",
            })

    return change_points


def _compute_edge_evolution(windows: list[dict], node_keys: list[str]) -> dict:
    """Track node-level out-strength evolution across windows."""
    node_evolution = {key: [] for key in node_keys}
    for w in windows:
        midpoint = w["window_start"] + (w["window_end"] - w["window_start"]) // 2
        for r in w["centrality_ranking"]:
            node_evolution[r["node_key"]].append({
                "window_midpoint": midpoint,
                "out_strength": r["out_strength"],
            })
    return node_evolution


def _generate_clinical_summary(
    keystone_shifts: list[dict],
    change_points: list[dict],
    density_trend: dict,
    n_windows: int,
) -> str:
    """Generate a plain-language summary of the dynamic network analysis."""
    parts = []

    if len(keystone_shifts) == 0:
        parts.append(
            "The keystone node has remained stable across all analysis windows. "
            "The primary maintaining mechanism appears consistent."
        )
    elif len(keystone_shifts) <= 2:
        nodes = list(set([s["from_keystone"] for s in keystone_shifts] + [s["to_keystone"] for s in keystone_shifts]))
        parts.append(
            f"The keystone node shifted {len(keystone_shifts)} time(s) between: "
            f"{', '.join(nodes)}. This may indicate the maintaining mechanism is "
            "reorganizing in response to treatment or contextual changes."
        )
    else:
        parts.append(
            f"The keystone node shifted {len(keystone_shifts)} times across {n_windows} windows. "
            "This instability suggests the network structure may not be settled — "
            "consider whether assessment timing or treatment changes are driving this."
        )

    major = [cp for cp in change_points if cp["severity"] == "major"]
    if major:
        parts.append(
            f"{len(major)} major structural change point(s) detected — "
            "the overall pattern of node importance shifted significantly. "
            "Review what was happening clinically at these time points."
        )

    direction = density_trend.get("direction", "stable")
    if direction == "loosening":
        parts.append(
            "Network density is declining over time — the symptom network is "
            "loosening. This is a positive treatment signal: maintaining connections "
            "between symptoms are weakening."
        )
    elif direction == "tightening":
        parts.append(
            "Network density is increasing — symptom connections are strengthening. "
            "This warrants clinical attention: the maintaining system may be "
            "consolidating or the patient may be in a difficult period."
        )
    else:
        parts.append("Network density is relatively stable across the assessment period.")

    return " ".join(parts)
