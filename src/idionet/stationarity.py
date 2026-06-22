"""
Stationarity testing.

Clinical question: "Is the patient's network still the same system, or has something shifted?"

VAR assumes stationarity (no trend, constant variance). In treatment, where the
whole point is change, this is almost certainly violated at some point. Rather than
treating stationarity violations as a problem to hide, the analysis surfaces them as
clinical information: the network may be reorganizing.

Implements:
1. ADF test (Augmented Dickey-Fuller) per node — tests for a unit root.
2. KPSS test per node — complementary test (null = stationarity).
3. Combined interpretation — four possible states per node.
4. Global summary — flags rolling-window analysis when >50% of nodes are non-stationary.
"""

import warnings

import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss


def run_stationarity_analysis(
    data: np.ndarray,
    node_keys: list[str],
    significance_level: float = 0.05,
) -> dict:
    """Test stationarity of each node's time series.

    Args:
        data: (n_obs, n_vars) matrix (raw or z-scored — ADF/KPSS work on both).
        node_keys: list of node key strings matching column order.
        significance_level: p-value threshold for the tests (default 0.05).

    Returns:
        dict with per-node results and a global summary.
    """
    n_obs, n_vars = data.shape
    node_results = []
    n_nonstationary = 0

    for i, key in enumerate(node_keys):
        series = data[:, i]
        result = _test_node_stationarity(series, key, significance_level)
        node_results.append(result)
        if result["interpretation"] in ("non_stationary", "trend_stationary"):
            n_nonstationary += 1

    prop_nonstationary = n_nonstationary / n_vars if n_vars > 0 else 0
    network_shifting = prop_nonstationary > 0.5

    if network_shifting:
        global_summary = (
            f"{n_nonstationary} of {n_vars} nodes show non-stationary patterns. "
            "The network may be reorganizing — consider rolling-window analysis "
            "to track how the network structure is changing over time."
        )
    elif n_nonstationary > 0:
        global_summary = (
            f"{n_nonstationary} of {n_vars} nodes show non-stationary patterns. "
            "The majority of the network is stable, but monitor these nodes for emerging shifts."
        )
    else:
        global_summary = (
            "All nodes show stationary patterns. The VAR stationarity assumption "
            "is reasonably met for this time period."
        )

    limitation_note = (
        "Stationarity was assessed using both ADF and KPSS tests per node. "
        f"With {n_obs} observations, these tests have limited statistical power. "
        "In treatment contexts where change is the therapeutic goal, stationarity "
        "violations are expected and clinically informative rather than purely "
        "methodological limitations."
    )

    return {
        "node_results": node_results,
        "n_nonstationary": n_nonstationary,
        "n_total": n_vars,
        "proportion_nonstationary": round(prop_nonstationary, 3),
        "network_shifting": network_shifting,
        "global_summary": global_summary,
        "limitation_note": limitation_note,
        "n_observations": n_obs,
        "significance_level": significance_level,
    }


def _test_node_stationarity(
    series: np.ndarray,
    node_key: str,
    significance_level: float = 0.05,
) -> dict:
    """Run ADF and KPSS on a single node's time series and combine the verdicts.

    Four possible states:
    - stationary: ADF rejects unit root AND KPSS does not reject stationarity.
    - trend_stationary: ADF rejects unit root BUT KPSS rejects stationarity.
    - uncertain: ADF fails to reject AND KPSS fails to reject (low power).
    - non_stationary: ADF fails to reject unit root AND KPSS rejects stationarity.
    """
    adf_result = _safe_adf(series)
    kpss_result = _safe_kpss(series)

    adf_rejects = adf_result["p_value"] < significance_level  # rejects unit root -> evidence for stationarity
    kpss_rejects = kpss_result["p_value"] < significance_level  # rejects stationarity -> evidence against

    if adf_rejects and not kpss_rejects:
        interpretation = "stationary"
        clinical_note = "This process is stable over the assessment period."
    elif adf_rejects and kpss_rejects:
        interpretation = "trend_stationary"
        clinical_note = (
            "This process has a directional trend (improving or worsening) "
            "but fluctuations around the trend are stable."
        )
    elif not adf_rejects and not kpss_rejects:
        interpretation = "uncertain"
        clinical_note = (
            "Tests are inconclusive — likely insufficient data to determine "
            "whether this process is stable or changing."
        )
    else:  # not adf_rejects and kpss_rejects
        interpretation = "non_stationary"
        clinical_note = (
            "This process is actively changing. The network structure involving "
            "this node may not be stable."
        )

    return {
        "node_key": node_key,
        "adf_statistic": adf_result["statistic"],
        "adf_p_value": adf_result["p_value"],
        "adf_rejects_unit_root": adf_rejects,
        "kpss_statistic": kpss_result["statistic"],
        "kpss_p_value": kpss_result["p_value"],
        "kpss_rejects_stationarity": kpss_rejects,
        "interpretation": interpretation,
        "clinical_note": clinical_note,
    }


def _safe_adf(series: np.ndarray) -> dict:
    """Run the ADF test with error handling for short or constant series."""
    try:
        result = adfuller(series, autolag="AIC")
        return {
            "statistic": round(float(result[0]), 4),
            "p_value": round(float(result[1]), 4),
            "lags_used": int(result[2]),
            "n_obs_used": int(result[3]),
        }
    except Exception:
        return {
            "statistic": None,
            "p_value": 1.0,  # conservative: don't reject
            "lags_used": None,
            "n_obs_used": None,
        }


def _safe_kpss(series: np.ndarray) -> dict:
    """Run the KPSS test with error handling."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = kpss(series, regression="c", nlags="auto")
        return {
            "statistic": round(float(result[0]), 4),
            "p_value": round(float(result[1]), 4),
            "lags_used": int(result[2]),
        }
    except Exception:
        return {
            "statistic": None,
            "p_value": 1.0,  # conservative: don't reject stationarity
            "lags_used": None,
        }
