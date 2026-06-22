"""
idionet — idiographic clinical network estimation.

Estimate person-specific (n=1) symptom networks from intensive longitudinal data
(ecological momentary assessment). Fit temporal (VAR) and contemporaneous
(partial-correlation) networks, rank nodes by centrality to identify the keystone
maintaining mechanism, and assess how trustworthy and how stable those estimates are.

Quick start:

    from idionet import compute_network, example_network

    ex = example_network(n_obs=120)
    result = compute_network(ex["data"], ex["node_keys"], ex["node_valences"])
    print(result["keystone_node"])
"""

from .network import compute_network, InsufficientDataError
from .centrality import compute_centrality
from .stationarity import run_stationarity_analysis
from .stability import run_stability_analysis
from .rolling import compute_rolling_networks, compute_tvvar
from .sensemaker import (
    compute_discrepancy_evolution,
    compute_signification_node_coupling,
    compute_narrative_keystone_analysis,
)
from .simulate import (
    simulate_var,
    to_slider_scale,
    example_network,
    example_sensemaker_data,
)

__version__ = "0.1.0"

__all__ = [
    "compute_network",
    "InsufficientDataError",
    "compute_centrality",
    "run_stationarity_analysis",
    "run_stability_analysis",
    "compute_rolling_networks",
    "compute_tvvar",
    "compute_discrepancy_evolution",
    "compute_signification_node_coupling",
    "compute_narrative_keystone_analysis",
    "simulate_var",
    "to_slider_scale",
    "example_network",
    "example_sensemaker_data",
]
