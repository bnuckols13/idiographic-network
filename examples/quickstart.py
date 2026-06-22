"""
Quickstart: fit an idiographic network on simulated EMA data.

Run from the repo root after `pip install -e .`:

    python examples/quickstart.py
"""

from idionet import compute_network, compute_rolling_networks, example_network


def main() -> None:
    # Generate a generic ED-shaped network with a known keystone (self_criticism).
    ex = example_network(n_obs=150, seed=7)
    data, keys, valences = ex["data"], ex["node_keys"], ex["node_valences"]

    print(f"Simulated {data.shape[0]} observations across {data.shape[1]} nodes.")
    print(f"Ground-truth keystone: {ex['true_keystone']}\n")

    # Diagnostics off here for speed; flip run_diagnostics=True for CS-coefficients + ADF/KPSS.
    result = compute_network(data, keys, valences, regularization="lasso", run_diagnostics=False)

    print(f"Recovered keystone:    {result['keystone_node']}")
    print(f"Model fit (BIC):       {result['model_fit']['bic']}")
    print(f"Non-zero temporal edges: {result['model_fit'].get('n_nonzero_edges')}\n")

    print("Centrality ranking (out-strength = how much a node drives the rest):")
    for r in result["centrality"]["ranking"]:
        print(f"  {r['node_key']:<22} out={r['out_strength']:>7.3f}  in={r['in_strength']:>7.3f}")

    if result["centrality"]["protective_nodes"]:
        print("\nProtective nodes:")
        for p in result["centrality"]["protective_nodes"]:
            print(f"  {p['node_key']:<22} negative influence={p['negative_influence']}")

    # Rolling-window view: does the keystone hold over time?
    rolling = compute_rolling_networks(data, keys, valences, window_size=30)
    if "summary" in rolling:
        print("\nRolling-window summary:")
        print(f"  {rolling['summary']}")


if __name__ == "__main__":
    main()
