"""
Synthetic EMA generators.

Nothing in this package ships patient data. To exercise the engine, validate edge
recovery, and seed the examples, this module simulates a stationary VAR(1) process
with a known coefficient matrix, then optionally rescales it to the 0-100 slider
range that ecological momentary assessment instruments produce.

`example_network()` returns a generic eight-node eating-disorder-shaped network —
constructs drawn from the published maintenance literature, not from any individual —
in which self_criticism is constructed to be the keystone driver and connection is a
protective positive node.
"""

import numpy as np


def simulate_var(
    coef_matrix: np.ndarray,
    n_obs: int = 90,
    noise_scale: float = 1.0,
    seed: int | None = None,
    burn_in: int = 50,
) -> np.ndarray:
    """Simulate a stationary VAR(1) process: x_t = A x_{t-1} + e_t.

    Args:
        coef_matrix: (n_vars, n_vars) transition matrix A. coef_matrix[i, j] is the
            effect of node j at t-1 on node i at t (row = outcome, col = predictor),
            matching the convention used throughout the engine.
        n_obs: number of observations to return.
        noise_scale: standard deviation of the Gaussian innovations.
        seed: optional RNG seed for reproducibility.
        burn_in: leading samples discarded so the process reaches its stationary regime.

    Returns:
        (n_obs, n_vars) float matrix.

    Raises:
        ValueError: if A is not square or is non-stationary (spectral radius >= 1).
    """
    A = np.asarray(coef_matrix, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("coef_matrix must be a square (n_vars, n_vars) array")

    spectral_radius = max(abs(np.linalg.eigvals(A)))
    if spectral_radius >= 1.0:
        raise ValueError(
            f"coef_matrix is non-stationary (spectral radius {spectral_radius:.3f} >= 1). "
            "Scale the coefficients down so the process is stable."
        )

    rng = np.random.default_rng(seed)
    n_vars = A.shape[0]
    total = n_obs + burn_in

    x = np.zeros((total, n_vars))
    for t in range(1, total):
        x[t] = A @ x[t - 1] + rng.normal(0.0, noise_scale, size=n_vars)

    return x[burn_in:]


def to_slider_scale(
    data: np.ndarray,
    low: float = 0.0,
    high: float = 100.0,
    clip: bool = True,
) -> np.ndarray:
    """Rescale standardized simulated data into an EMA-style slider range.

    Each column is mapped so that roughly +/- 2.5 SD spans the slider, mimicking the
    bounded 0-100 ratings collected in practice. Purely cosmetic for examples; the
    engine z-scores internally regardless.
    """
    mid = (low + high) / 2.0
    span = (high - low) / 5.0  # ~2.5 SD on each side of center
    scaled = mid + data * span
    if clip:
        scaled = np.clip(scaled, low, high)
    return scaled


def example_network(
    n_obs: int = 90,
    seed: int = 7,
    as_slider: bool = False,
) -> dict:
    """Build a generic eight-node ED-shaped network with a known keystone.

    The transition matrix is hand-set so that self_criticism has the highest
    out-strength (the keystone) and connection (a positive-valence node) exerts
    negative influence on pathological nodes (protective). No patient data is used.

    Returns:
        dict with data, node_keys, node_valences, node_labels, true_coef, true_keystone.
    """
    node_keys = [
        "self_criticism",
        "body_dissatisfaction",
        "restriction_urge",
        "anxiety",
        "fullness_distress",
        "social_withdrawal",
        "mood",            # lower = worse; modeled as a pathological-direction node here
        "connection",      # positive-valence, protective
    ]
    node_labels = {
        "self_criticism": "Harsh self-judgment",
        "body_dissatisfaction": "Body dissatisfaction",
        "restriction_urge": "Urge to restrict",
        "anxiety": "Anxiety",
        "fullness_distress": "Distress at fullness",
        "social_withdrawal": "Pulling away from people",
        "mood": "Low mood",
        "connection": "Felt connection to others",
    }
    node_valences = {
        "self_criticism": "ed_specific",
        "body_dissatisfaction": "ed_specific",
        "restriction_urge": "ed_specific",
        "anxiety": "negative",
        "fullness_distress": "ed_specific",
        "social_withdrawal": "negative",
        "mood": "negative",
        "connection": "positive",
    }

    n = len(node_keys)
    idx = {k: i for i, k in enumerate(node_keys)}
    A = np.zeros((n, n))

    # Modest autoregression on every node (persistence).
    np.fill_diagonal(A, 0.30)

    def edge(src: str, dst: str, w: float) -> None:
        # A[outcome, predictor]: effect of src at t-1 on dst at t.
        A[idx[dst], idx[src]] += w

    # self_criticism drives most of the system -> engineered keystone.
    edge("self_criticism", "body_dissatisfaction", 0.35)
    edge("self_criticism", "restriction_urge", 0.30)
    edge("self_criticism", "anxiety", 0.28)
    edge("self_criticism", "mood", 0.25)
    edge("self_criticism", "social_withdrawal", 0.22)

    # Downstream pathological cascade.
    edge("body_dissatisfaction", "restriction_urge", 0.25)
    edge("restriction_urge", "fullness_distress", 0.20)
    edge("anxiety", "social_withdrawal", 0.18)
    edge("social_withdrawal", "mood", 0.15)

    # connection is protective: it dampens pathological nodes (negative edges).
    edge("connection", "self_criticism", -0.20)
    edge("connection", "social_withdrawal", -0.22)
    edge("connection", "mood", -0.18)

    # Keep the process comfortably stationary.
    spectral_radius = max(abs(np.linalg.eigvals(A)))
    if spectral_radius >= 0.95:
        A *= 0.95 / spectral_radius

    data = simulate_var(A, n_obs=n_obs, noise_scale=1.0, seed=seed)
    if as_slider:
        data = to_slider_scale(data)

    return {
        "data": data,
        "node_keys": node_keys,
        "node_valences": node_valences,
        "node_labels": node_labels,
        "true_coef": A,
        "true_keystone": "self_criticism",
    }


def example_sensemaker_data(n_obs: int = 40, seed: int = 21) -> dict:
    """Build synthetic SenseMaker inputs paired with a network keystone.

    Three triad corners map to three domains (self, body, social). At each check-in the
    patient places inside the triad, and the EMA node values for a domain rise with that
    domain's coordinate, so domain-matched nodes correlate with their corner (coupling
    validity should come out "supported"). The patient's placement drifts toward the
    "self" corner over time while the VAR keystone stays a self-domain node, so alignment
    increases (convergence should read "converging"). Narratives written on high-keystone
    days carry more self/body/emotion language than low-keystone days.

    No patient data is used; everything is generated from the seeded RNG.
    """
    rng = np.random.default_rng(seed)

    corner_domains = {"a": "self", "b": "body", "c": "social"}
    corner_domains_rich = {
        "a": {"domain": "self", "label": "It's how I treat myself"},
        "b": {"domain": "body", "label": "It's my body"},
        "c": {"domain": "social", "label": "It's other people"},
    }
    node_domains = {
        "self_criticism": "self",
        "anxiety": "self",
        "body_dissatisfaction": "body",
        "fullness_distress": "body",
        "social_withdrawal": "social",
        "connection": "social",
    }
    node_keys = list(node_domains)

    significations, paired, networks, narratives = [], [], [], []

    for t in range(n_obs):
        # Dirichlet placement with weight on the "self" corner growing over time.
        bias = np.array([1.0 + 2.0 * (t / max(n_obs - 1, 1)), 1.0, 1.0])
        ca, cb, cc = rng.dirichlet(bias)

        significations.append({"timestamp": t, "coord_a": ca, "coord_b": cb, "coord_c": cc})

        domain_coord = {"self": ca, "body": cb, "social": cc}
        nodes = {
            k: float(np.clip(domain_coord[node_domains[k]] * 100 + rng.normal(0, 8), 0, 100))
            for k in node_keys
        }
        paired.append({"coord_a": ca, "coord_b": cb, "coord_c": cc, "nodes": nodes})

        # The statistical keystone stays a self-domain node throughout.
        networks.append({"timestamp": t, "keystone_node": "self_criticism"})

        ks_val = nodes["self_criticism"]
        if ks_val >= 50:
            text = ("I felt anxious and kept criticizing myself; my body felt wrong "
                    "and I wanted to restrict.")
        else:
            text = "A calmer day. I talked with a friend and felt some connection and support."
        narratives.append({"narrative": text, "keystone_value": ks_val, "timestamp": t})

    return {
        "significations": significations,
        "paired": paired,
        "networks": networks,
        "narratives": narratives,
        "node_domains": node_domains,
        "corner_domains": corner_domains,
        "corner_domains_rich": corner_domains_rich,
        "keystone_node": "self_criticism",
    }
