"""
SenseMaker-network integration.

This is the research contribution: combining SenseMaker-style self-signification with
VAR network analysis in a clinical population. A patient places each check-in inside a
triad (three corners, each tied to a domain), producing barycentric coordinates that sum
to one. Those coordinates are the patient's self-model of what drives their state. The
VAR network produces a statistical model of the same thing. The gap between them is the
object of study.

Three analyses:
1. Discrepancy evolution — does the patient's self-reported driver domain match the
   VAR-identified keystone domain, and how does that alignment change over treatment?
2. Signification-node coupling — do barycentric coordinates correlate with the node
   time series they should, validating signification as a clinical measure?
3. Narrative-keystone analysis — do narratives written during high-keystone periods
   differ linguistically from those written during low-keystone periods?

Like the rest of idionet, this module is storage-agnostic: it takes plain dicts and
lists, not database rows. Assemble the inputs from whatever store holds the data.

Input conventions:
- A signification is {"timestamp": <orderable>, "coord_a": float, "coord_b": float,
  "coord_c": float}; coordinates should sum to ~1.
- corner_domains maps triad corners to domains: {"a": <domain>, "b": <domain>, "c": <domain>}.
  For coupling, pass the richer form {"a": {"domain": ..., "label": ...}, ...}.
- A network record is {"timestamp": <orderable>, "keystone_node": <node_key>} (or supply
  "keystone_domain" directly).
- node_domain_map maps node_key -> domain.
"""

import numpy as np
from scipy import stats as sp_stats


def compute_discrepancy_evolution(
    significations: list[dict],
    networks: list[dict],
    corner_domains: dict,
    node_domain_map: dict | None = None,
) -> dict:
    """Track how the gap between self-signification and the VAR keystone evolves.

    For each signification, the patient's self-reported driver domain (the corner with
    the highest coordinate) is compared with the keystone domain of the most recent
    network computed at or before that check-in.

    Returns per-signification alignment, a convergence metric, a discrepancy pattern,
    and a plain-language summary.
    """
    node_domain_map = node_domain_map or {}

    if not significations:
        return {"error": "No significations provided", "points": []}

    # Chronological order (timestamps must be orderable: datetimes, floats, or ISO strings).
    sigs = sorted(significations, key=lambda s: s["timestamp"])
    nets = sorted(networks, key=lambda n: n["timestamp"]) if networks else []

    def keystone_domain_of(net: dict) -> str | None:
        if "keystone_domain" in net and net["keystone_domain"] is not None:
            return net["keystone_domain"]
        ks = net.get("keystone_node")
        return node_domain_map.get(ks) if ks is not None else None

    points = []
    for sig in sigs:
        coords = {"a": sig["coord_a"], "b": sig["coord_b"], "c": sig["coord_c"]}
        modal_corner = max(coords, key=coords.get)
        self_domain = corner_domains[modal_corner]
        self_confidence = coords[modal_corner]

        # Nearest network at or before this signification (fall back to earliest).
        nearest = None
        for net in reversed(nets):
            if net["timestamp"] <= sig["timestamp"]:
                nearest = net
                break
        if nearest is None and nets:
            nearest = nets[0]

        keystone_node = nearest.get("keystone_node") if nearest else None
        keystone_domain = keystone_domain_of(nearest) if nearest else None
        aligned = (self_domain == keystone_domain) if keystone_domain else None

        points.append({
            "timestamp": sig["timestamp"],
            "self_domain": self_domain,
            "self_confidence": round(self_confidence, 3),
            "coord_a": round(sig["coord_a"], 3),
            "coord_b": round(sig["coord_b"], 3),
            "coord_c": round(sig["coord_c"], 3),
            "keystone_node": keystone_node,
            "keystone_domain": keystone_domain,
            "aligned": aligned,
        })

    aligned_points = [p for p in points if p["aligned"] is not None]
    convergence = _compute_convergence(aligned_points)
    pattern = _compute_discrepancy_pattern(points, corner_domains)
    summary = _generate_discrepancy_summary(points, convergence, pattern)

    return {
        "points": points,
        "convergence": convergence,
        "pattern": pattern,
        "summary": summary,
        "n_significations": len(points),
        "corner_domains": corner_domains,
    }


def compute_signification_node_coupling(
    paired_data: list[dict],
    node_domains: dict,
    corner_domains: dict,
) -> dict:
    """Correlate barycentric coordinates with the EMA node values at the same check-in.

    Answers: when the patient places toward the "body" corner, are body-related nodes
    actually elevated? Strong domain-matched correlations validate self-signification
    as a measure of real clinical state.

    Args:
        paired_data: list of {"coord_a", "coord_b", "coord_c", "nodes": {node_key: value}}.
        node_domains: {node_key: domain}.
        corner_domains: {"a": {"domain":.., "label":..}, "b": {...}, "c": {...}}.

    Returns:
        Per-corner, per-node Spearman correlations with significance, plus a validation summary.
    """
    if len(paired_data) < 5:
        return {"error": f"Need at least 5 paired observations, got {len(paired_data)}", "couplings": []}

    node_keys = list(node_domains.keys())

    coords_a = np.array([d["coord_a"] for d in paired_data])
    coords_b = np.array([d["coord_b"] for d in paired_data])
    coords_c = np.array([d["coord_c"] for d in paired_data])

    couplings = {}
    for corner_key, coords in [("a", coords_a), ("b", coords_b), ("c", coords_c)]:
        corner_info = corner_domains[corner_key]
        corner_couplings = []

        for node_key in node_keys:
            values = np.array([d["nodes"][node_key] for d in paired_data])
            if np.std(coords) == 0 or np.std(values) == 0:
                continue

            r, p = sp_stats.spearmanr(coords, values)
            node_domain = node_domains.get(node_key)
            corner_couplings.append({
                "node_key": node_key,
                "node_domain": node_domain,
                "correlation": round(float(r), 4),
                "p_value": round(float(p), 4),
                "significant": bool(p < 0.05),
                "domain_match": bool(node_domain == corner_info["domain"]),
            })

        corner_couplings.sort(key=lambda c: abs(c["correlation"]), reverse=True)
        couplings[corner_key] = {
            "domain": corner_info["domain"],
            "label": corner_info.get("label"),
            "node_correlations": corner_couplings,
        }

    validation = _compute_validation_summary(couplings, corner_domains)

    return {
        "couplings": couplings,
        "validation": validation,
        "n_paired_observations": len(paired_data),
    }


def compute_narrative_keystone_analysis(
    narrative_data: list[dict],
    keystone_node: str | None = None,
    keystone_label: str | None = None,
) -> dict:
    """Compare narrative language during high- vs low-keystone periods (median split).

    Args:
        narrative_data: list of {"narrative": str, "keystone_value": float, "timestamp": ...}.
        keystone_node: optional key of the keystone node, for labeling.
        keystone_label: optional human label for the keystone node.

    Returns:
        Counts and linguistic features for the high- and low-keystone narrative sets,
        plus a feature comparison.
    """
    if len(narrative_data) < 3:
        return {"error": f"Need at least 3 narratives, got {len(narrative_data)}"}

    keystone_values = [n["keystone_value"] for n in narrative_data]
    median_val = float(np.median(keystone_values))
    high_narratives = [n for n in narrative_data if n["keystone_value"] >= median_val]
    low_narratives = [n for n in narrative_data if n["keystone_value"] < median_val]

    high_features = _analyze_narrative_features([n["narrative"] for n in high_narratives])
    low_features = _analyze_narrative_features([n["narrative"] for n in low_narratives])
    comparison = _compare_narrative_features(high_features, low_features)

    return {
        "keystone_node": keystone_node,
        "keystone_label": keystone_label,
        "median_split_value": round(median_val, 1),
        "high_keystone_narratives": {
            "count": len(high_narratives),
            "features": high_features,
            "examples_timestamps": [n["timestamp"] for n in high_narratives[:3]],
        },
        "low_keystone_narratives": {
            "count": len(low_narratives),
            "features": low_features,
            "examples_timestamps": [n["timestamp"] for n in low_narratives[:3]],
        },
        "comparison": comparison,
    }


# --- Helper functions (pure; ported unchanged from the clinical tool) ---


def _compute_convergence(aligned_points: list[dict]) -> dict:
    """Check whether alignment rate increases over time (insight development)."""
    if len(aligned_points) < 6:
        return {"trend": "insufficient_data", "n_points": len(aligned_points)}

    mid = len(aligned_points) // 2
    early = aligned_points[:mid]
    late = aligned_points[mid:]

    early_rate = sum(1 for p in early if p["aligned"]) / len(early) if early else 0
    late_rate = sum(1 for p in late if p["aligned"]) / len(late) if late else 0
    delta = late_rate - early_rate

    if delta > 0.15:
        trend = "converging"
        note = (
            "Patient's self-model is becoming more aligned with the statistical model. "
            "This may indicate developing insight into maintaining mechanisms."
        )
    elif delta < -0.15:
        trend = "diverging"
        note = (
            "Patient's self-model is becoming less aligned with the statistical model. "
            "Explore whether new symptoms or contexts are shifting the patient's experience."
        )
    else:
        trend = "stable"
        note = "No significant change in alignment between self-model and statistical model."

    return {
        "trend": trend,
        "early_alignment_rate": round(early_rate, 3),
        "late_alignment_rate": round(late_rate, 3),
        "delta": round(delta, 3),
        "note": note,
        "n_points": len(aligned_points),
    }


def _compute_discrepancy_pattern(points: list[dict], corner_domains: dict) -> dict:
    """Characterize the discrepancy — what does the patient consistently over/under-report?"""
    domain_counts = {"self": 0, "other": 0}

    for p in points:
        if p["aligned"] is True:
            domain_counts["self"] += 1
        elif p["aligned"] is False:
            domain_counts["other"] += 1

    misaligned = [p for p in points if p["aligned"] is False]
    self_domain_when_misaligned = {}
    keystone_domain_when_misaligned = {}

    for p in misaligned:
        sd = p["self_domain"]
        kd = p["keystone_domain"]
        self_domain_when_misaligned[sd] = self_domain_when_misaligned.get(sd, 0) + 1
        if kd:
            keystone_domain_when_misaligned[kd] = keystone_domain_when_misaligned.get(kd, 0) + 1

    return {
        "n_aligned": domain_counts["self"],
        "n_misaligned": domain_counts["other"],
        "alignment_rate": round(domain_counts["self"] / len(points), 3) if points else 0,
        "self_domains_when_misaligned": self_domain_when_misaligned,
        "keystone_domains_when_misaligned": keystone_domain_when_misaligned,
    }


def _generate_discrepancy_summary(points: list[dict], convergence: dict, pattern: dict) -> str:
    """Plain-language clinical summary of the discrepancy analysis."""
    parts = []
    rate = pattern.get("alignment_rate", 0)
    n = len(points)

    if n == 0:
        return "No signification data available for discrepancy analysis."

    if rate > 0.7:
        parts.append(
            f"Patient's self-model aligns with the statistical model {rate:.0%} of the time "
            f"({pattern['n_aligned']}/{n} check-ins). The patient has good insight into "
            "what maintains their symptoms."
        )
    elif rate > 0.4:
        parts.append(
            f"Patient's self-model partially aligns with the statistical model ({rate:.0%}). "
            "There are meaningful discrepancies that may be clinically informative."
        )
    else:
        parts.append(
            f"Patient's self-model diverges from the statistical model ({rate:.0%} alignment). "
            "The patient may not recognize the primary maintaining mechanism."
        )

    mis_domains = pattern.get("self_domains_when_misaligned", {})
    if mis_domains:
        top_self = max(mis_domains, key=mis_domains.get)
        parts.append(
            f"When misaligned, the patient most often identifies '{top_self}' as the driver."
        )

    trend = convergence.get("trend", "unknown")
    if trend == "converging":
        parts.append(
            "Alignment is increasing over time — the patient appears to be developing "
            "insight into their maintaining mechanisms."
        )
    elif trend == "diverging":
        parts.append(
            "Alignment is decreasing — the patient's self-understanding may be shifting "
            "away from what the data shows. Explore this in session."
        )

    return " ".join(parts)


def _analyze_narrative_features(narratives: list[str]) -> dict:
    """Basic linguistic feature extraction. Pattern matching, not NLP."""
    if not narratives:
        return {
            "count": 0, "avg_word_count": 0, "ed_terms": 0,
            "emotion_terms": 0, "social_terms": 0, "body_terms": 0,
            "negation_rate": 0, "first_person_rate": 0,
        }

    word_counts = [len(n.split()) for n in narratives]
    all_text = " ".join(narratives).lower()
    total_words = sum(word_counts)

    ed_terms = _count_terms(all_text, [
        "restrict", "binge", "purge", "eat", "food", "meal", "calories",
        "weight", "fat", "thin", "diet", "hunger", "full", "empty",
    ])
    emotion_terms = _count_terms(all_text, [
        "feel", "felt", "feeling", "anxious", "angry", "sad", "scared",
        "overwhelm", "numb", "panic", "worry", "stress", "calm", "happy",
        "afraid", "frustrat", "hopeless", "helpless",
    ])
    social_terms = _count_terms(all_text, [
        "friend", "family", "mom", "dad", "parent", "partner", "therapist",
        "group", "people", "alone", "lonely", "connect", "support", "talk",
        "relationship", "trust", "safe",
    ])
    body_terms = _count_terms(all_text, [
        "body", "stomach", "chest", "head", "heart", "skin", "mirror",
        "shape", "size", "appearance", "look", "ugly", "disgust",
    ])
    negation_count = _count_terms(all_text, [
        "not", "never", "no", "can't", "won't", "don't", "didn't",
        "couldn't", "shouldn't", "nothing", "nobody", "nowhere",
    ])
    first_person = _count_terms(all_text, ["i ", "i'm", "i've", "my ", "me ", "myself"])

    return {
        "count": len(narratives),
        "avg_word_count": round(float(np.mean(word_counts)), 1) if word_counts else 0,
        "ed_terms": ed_terms,
        "emotion_terms": emotion_terms,
        "social_terms": social_terms,
        "body_terms": body_terms,
        "negation_rate": round(negation_count / max(total_words, 1), 3),
        "first_person_rate": round(first_person / max(total_words, 1), 3),
    }


def _count_terms(text: str, terms: list[str]) -> int:
    """Count occurrences of terms in text (substring match)."""
    return sum(text.count(term) for term in terms)


def _compare_narrative_features(high: dict, low: dict) -> dict:
    """Compare high-keystone vs low-keystone narrative features."""
    comparisons = {}
    feature_keys = [
        "avg_word_count", "ed_terms", "emotion_terms",
        "social_terms", "body_terms", "negation_rate", "first_person_rate",
    ]

    for key in feature_keys:
        h = high.get(key, 0)
        l = low.get(key, 0)
        if l > 0:
            ratio = round(h / l, 2)
        elif h > 0:
            ratio = float("inf")
        else:
            ratio = 1.0

        comparisons[key] = {
            "high_keystone": h,
            "low_keystone": l,
            "ratio": ratio if ratio != float("inf") else "n/a",
            "direction": "higher" if h > l * 1.2 else "lower" if h < l * 0.8 else "similar",
        }

    notable = []
    for key, comp in comparisons.items():
        if comp["direction"] == "higher":
            notable.append(f"{key.replace('_', ' ')} is elevated during high-keystone periods")
        elif comp["direction"] == "lower":
            notable.append(f"{key.replace('_', ' ')} is reduced during high-keystone periods")

    interpretation = (
        "Notable differences between high and low keystone narratives: "
        + "; ".join(notable) + "."
        if notable
        else "No notable differences between high and low keystone period narratives."
    )

    return {"features": comparisons, "interpretation": interpretation}


def _compute_validation_summary(couplings: dict, corner_domains: dict) -> dict:
    """Check whether domain-matched nodes correlate more strongly with their corner."""
    matched_corrs = []
    unmatched_corrs = []

    for corner_key, corner_data in couplings.items():
        for nc in corner_data["node_correlations"]:
            r = abs(nc["correlation"])
            if nc["domain_match"]:
                matched_corrs.append(r)
            else:
                unmatched_corrs.append(r)

    avg_matched = round(float(np.mean(matched_corrs)), 3) if matched_corrs else 0
    avg_unmatched = round(float(np.mean(unmatched_corrs)), 3) if unmatched_corrs else 0

    if avg_matched > avg_unmatched + 0.1:
        validity = "supported"
        note = (
            "Domain-matched nodes show stronger correlations with their triad corner "
            f"(avg |r| = {avg_matched}) than unmatched nodes (avg |r| = {avg_unmatched}). "
            "This supports the validity of self-signification as a clinical measure."
        )
    elif avg_matched > avg_unmatched:
        validity = "weak"
        note = (
            "Domain-matched correlations are slightly stronger but the difference is small. "
            "More data needed to establish signification validity."
        )
    else:
        validity = "not_supported"
        note = (
            "Domain-matched nodes do not show stronger correlations with their corner. "
            "Signification may not be capturing domain-specific clinical state."
        )

    return {
        "validity": validity,
        "avg_matched_correlation": avg_matched,
        "avg_unmatched_correlation": avg_unmatched,
        "n_matched": len(matched_corrs),
        "n_unmatched": len(unmatched_corrs),
        "note": note,
    }
