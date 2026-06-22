"""
Centrality computation for idiographic networks.

Computes:
- Out-strength (temporal): sum of outgoing edge weights — primary clinical metric
- In-strength (temporal): what is being driven
- Strength (contemporaneous): total connectivity at a moment
- Bridge centrality: structural importance via betweenness

Notes:
- Self-loops (autoregressive effects) are excluded from all centrality calculations.
- Protective nodes must have valence == 'positive' AND negative temporal edges
  to negative / ed_specific nodes.
"""

import networkx as nx


def compute_centrality(
    temporal_edges: list[dict],
    contemporaneous_edges: list[dict],
    node_keys: list[str],
    node_valences: dict[str, str] | None = None,
) -> dict:
    """Compute all centrality metrics and return structured results.

    Args:
        node_valences: mapping of node_key -> valence ('positive', 'negative', 'ed_specific').
                       Required for correct protective-node identification.
    """
    if node_valences is None:
        node_valences = {}

    # Filter out self-loops (autoregressive effects) from all calculations
    temporal_inter = [e for e in temporal_edges if e["from"] != e["to"]]
    contemp_inter = [e for e in contemporaneous_edges if e["from"] != e["to"]]

    # Directed graph for the temporal network (inter-node only)
    G_temporal = nx.DiGraph()
    G_temporal.add_nodes_from(node_keys)
    for e in temporal_inter:
        G_temporal.add_edge(e["from"], e["to"], weight=e["weight"])

    # Undirected graph for the contemporaneous network
    G_contemp = nx.Graph()
    G_contemp.add_nodes_from(node_keys)
    for e in contemp_inter:
        G_contemp.add_edge(e["from"], e["to"], weight=e["weight"])

    # Temporal centrality (self-loops excluded)
    out_strength = {}
    in_strength = {}
    for node in node_keys:
        out_strength[node] = sum(
            abs(G_temporal[node][succ]["weight"])
            for succ in G_temporal.successors(node)
        )
        in_strength[node] = sum(
            abs(G_temporal[pred][node]["weight"])
            for pred in G_temporal.predecessors(node)
        )

    # Contemporaneous strength
    contemp_strength = {}
    for node in node_keys:
        contemp_strength[node] = sum(
            abs(G_contemp[node][neighbor]["weight"])
            for neighbor in G_contemp.neighbors(node)
        )

    # Bridge centrality (betweenness on the temporal graph)
    bridge = nx.betweenness_centrality(G_temporal, weight="weight")

    # Ranking by out-strength (primary clinical metric)
    ranking = sorted(
        [
            {
                "node_key": k,
                "out_strength": round(out_strength[k], 4),
                "in_strength": round(in_strength[k], 4),
                "contemp_strength": round(contemp_strength[k], 4),
                "bridge_centrality": round(bridge.get(k, 0), 4),
            }
            for k in node_keys
        ],
        key=lambda x: x["out_strength"],
        reverse=True,
    )

    # Protective nodes must be:
    #   (a) valence == 'positive'  AND
    #   (b) have negative temporal edges toward negative / ed_specific nodes
    pathological_valences = {"negative", "ed_specific"}
    protective = []
    for node in node_keys:
        valence = node_valences.get(node, "unknown")
        if valence != "positive":
            continue
        neg_to_pathological = sum(
            G_temporal[node][succ]["weight"]
            for succ in G_temporal.successors(node)
            if G_temporal[node][succ]["weight"] < 0
            and node_valences.get(succ, "unknown") in pathological_valences
        )
        if neg_to_pathological < -0.05:
            protective.append({
                "node_key": node,
                "negative_influence": round(neg_to_pathological, 4),
            })

    return {
        "ranking": ranking,
        "protective_nodes": protective,
        "keystone_node": ranking[0]["node_key"] if ranking else None,
        "keystone_type": "temporal_driver",
    }
