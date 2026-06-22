"""
SenseMaker integration: couple self-signification to the VAR keystone.

Run from the repo root after `pip install -e .`:

    python examples/sensemaker.py
"""

from idionet import (
    compute_discrepancy_evolution,
    compute_signification_node_coupling,
    compute_narrative_keystone_analysis,
    example_sensemaker_data,
)


def main() -> None:
    sm = example_sensemaker_data(n_obs=60, seed=21)

    print("1. Signification-node coupling (does self-report track clinical state?)")
    coupling = compute_signification_node_coupling(
        sm["paired"], sm["node_domains"], sm["corner_domains_rich"]
    )
    val = coupling["validation"]
    print(f"   validity: {val['validity']}")
    print(f"   matched |r|={val['avg_matched_correlation']}  unmatched |r|={val['avg_unmatched_correlation']}")
    print(f"   {val['note']}\n")

    print("2. Discrepancy evolution (does the patient's self-model match the keystone?)")
    disc = compute_discrepancy_evolution(
        sm["significations"], sm["networks"], sm["corner_domains"], sm["node_domains"]
    )
    print(f"   alignment rate: {disc['pattern']['alignment_rate']:.0%}")
    print(f"   convergence: {disc['convergence']['trend']}")
    print(f"   {disc['summary']}\n")

    print("3. Narrative-keystone analysis (does language differ when the keystone is active?)")
    narr = compute_narrative_keystone_analysis(sm["narratives"], keystone_node=sm["keystone_node"])
    print(f"   high-keystone narratives: {narr['high_keystone_narratives']['count']}")
    print(f"   low-keystone narratives:  {narr['low_keystone_narratives']['count']}")
    print(f"   {narr['comparison']['interpretation']}")


if __name__ == "__main__":
    main()
