"""Tests for idionet.

These run entirely on simulated data. The central test is edge recovery: given a
known VAR transition matrix where one node is constructed to drive the system, the
engine should rank that node as the keystone.
"""

import numpy as np
import pytest

from idionet import (
    compute_network,
    compute_centrality,
    compute_rolling_networks,
    run_stationarity_analysis,
    run_stability_analysis,
    compute_discrepancy_evolution,
    compute_signification_node_coupling,
    compute_narrative_keystone_analysis,
    simulate_var,
    example_network,
    example_sensemaker_data,
    InsufficientDataError,
)


def test_simulate_var_shape_and_stationarity():
    A = np.array([[0.4, 0.1], [0.0, 0.3]])
    data = simulate_var(A, n_obs=100, seed=1)
    assert data.shape == (100, 2)
    assert np.isfinite(data).all()


def test_simulate_var_rejects_nonstationary():
    A = np.array([[1.2, 0.0], [0.0, 0.5]])  # spectral radius > 1
    with pytest.raises(ValueError):
        simulate_var(A, n_obs=50, seed=1)


def test_keystone_recovery_lasso():
    """The engineered keystone should come out on top under LASSO."""
    ex = example_network(n_obs=300, seed=7)
    result = compute_network(
        ex["data"], ex["node_keys"], ex["node_valences"],
        regularization="lasso", run_diagnostics=False,
    )
    assert result["keystone_node"] == ex["true_keystone"]


def test_keystone_recovery_unpenalized():
    """Recovery should also hold for the unpenalized VAR path."""
    ex = example_network(n_obs=300, seed=11)
    result = compute_network(
        ex["data"], ex["node_keys"], ex["node_valences"],
        regularization="none", run_diagnostics=False,
    )
    assert result["keystone_node"] == ex["true_keystone"]


def test_protective_node_detected():
    """`connection` is wired with negative edges to pathological nodes."""
    ex = example_network(n_obs=400, seed=3)
    result = compute_network(
        ex["data"], ex["node_keys"], ex["node_valences"],
        regularization="none", run_diagnostics=False,
    )
    protective_keys = {p["node_key"] for p in result["centrality"]["protective_nodes"]}
    assert "connection" in protective_keys


def test_insufficient_data_raises():
    ex = example_network(n_obs=10, seed=1)
    with pytest.raises(InsufficientDataError):
        compute_network(ex["data"], ex["node_keys"], ex["node_valences"], min_observations=21)


def test_shape_mismatch_raises():
    data = np.zeros((30, 3))
    with pytest.raises(ValueError):
        compute_network(data, ["a", "b"], {})  # 3 cols, 2 keys


def test_self_loops_excluded_from_centrality():
    edges = [
        {"from": "a", "to": "a", "weight": 0.9, "type": "temporal"},  # self-loop, must be ignored
        {"from": "a", "to": "b", "weight": 0.5, "type": "temporal"},
    ]
    cent = compute_centrality(edges, [], ["a", "b"], {"a": "negative", "b": "negative"})
    a_row = next(r for r in cent["ranking"] if r["node_key"] == "a")
    assert a_row["out_strength"] == pytest.approx(0.5)  # only the a->b edge counts


def test_stationarity_runs_on_stable_series():
    ex = example_network(n_obs=120, seed=5)
    stat = run_stationarity_analysis(ex["data"], ex["node_keys"])
    assert stat["n_total"] == len(ex["node_keys"])
    assert "global_summary" in stat


def test_stability_runs_and_reports_tier():
    ex = example_network(n_obs=120, seed=5)
    stab = run_stability_analysis(ex["data"], ex["node_keys"], ex["node_valences"], n_bootstrap=60)
    assert stab["confidence_tier"] in {"high", "moderate", "low"}
    assert "cs_coefficients" in stab


def test_rolling_window_keystone_stable():
    """With a fixed generating process, the keystone should mostly hold across windows."""
    ex = example_network(n_obs=200, seed=7)
    rolling = compute_rolling_networks(ex["data"], ex["node_keys"], ex["node_valences"], window_size=40)
    keystones = [w["keystone"] for w in rolling["windows"]]
    assert len(keystones) > 0
    # The engineered keystone should dominate the windows.
    dominant = max(set(keystones), key=keystones.count)
    assert dominant == ex["true_keystone"]


# --- SenseMaker integration ---


def test_signification_coupling_validates():
    """Domain-matched nodes should correlate more strongly with their corner."""
    sm = example_sensemaker_data(n_obs=60, seed=21)
    result = compute_signification_node_coupling(
        sm["paired"], sm["node_domains"], sm["corner_domains_rich"]
    )
    assert result["n_paired_observations"] == 60
    val = result["validation"]
    assert val["avg_matched_correlation"] > val["avg_unmatched_correlation"]
    assert val["validity"] in {"supported", "weak"}


def test_coupling_requires_minimum_observations():
    sm = example_sensemaker_data(n_obs=4, seed=1)
    result = compute_signification_node_coupling(
        sm["paired"], sm["node_domains"], sm["corner_domains_rich"]
    )
    assert "error" in result


def test_discrepancy_evolution_runs_and_aligns():
    """Keystone is a self node; placement drifts to self -> alignment should be high/rising."""
    sm = example_sensemaker_data(n_obs=60, seed=21)
    result = compute_discrepancy_evolution(
        sm["significations"], sm["networks"], sm["corner_domains"], sm["node_domains"]
    )
    assert result["n_significations"] == 60
    assert 0.0 <= result["pattern"]["alignment_rate"] <= 1.0
    # Late alignment should not be lower than early (insight grows or holds).
    conv = result["convergence"]
    if conv["trend"] != "insufficient_data":
        assert conv["late_alignment_rate"] >= conv["early_alignment_rate"] - 0.05


def test_narrative_keystone_split():
    sm = example_sensemaker_data(n_obs=40, seed=21)
    result = compute_narrative_keystone_analysis(
        sm["narratives"], keystone_node=sm["keystone_node"]
    )
    assert result["high_keystone_narratives"]["count"] >= 1
    assert result["low_keystone_narratives"]["count"] >= 1
    assert "comparison" in result
