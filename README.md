# idionet

Estimate person-specific symptom networks from intensive longitudinal data.

A clinician collects ecological momentary assessment (EMA) ratings several times a day on a handful of symptom processes, and after three weeks the question is no longer whether the patient is improving but which process holds the rest in place. `idionet` answers that question with an n=1 network: it fits the temporal and contemporaneous dependencies among nodes, ranks each node by how much it drives the others, and names the node with the highest out-strength as the keystone, so the intervention targets the mechanism rather than the diagnosis.

The library is the analytic core extracted from a clinical tool built for eating disorder treatment. It carries no patient data. Everything here runs on a simulated VAR process whose structure you control.

## Install

```bash
pip install -e .          # from a clone
pip install -e ".[dev]"   # with pytest
```

Requires Python 3.10+, numpy, scipy, scikit-learn, statsmodels, networkx.

## Use

```python
from idionet import compute_network, example_network

ex = example_network(n_obs=150)          # generic 8-node ED-shaped network, known keystone
result = compute_network(
    ex["data"],                          # (n_obs, n_vars) matrix, rows chronological
    ex["node_keys"],                     # node identifiers in column order
    ex["node_valences"],                 # optional: 'positive' | 'negative' | 'ed_specific'
)

print(result["keystone_node"])           # -> 'self_criticism'
for r in result["centrality"]["ranking"]:
    print(r["node_key"], r["out_strength"])
```

Bring your own data by assembling a matrix whose rows are time points and whose columns are nodes, in the same order as `node_keys`. The engine z-scores each column internally.

## Method

The estimation follows the idiographic-network approach standard in the EMA literature (Epskamp, Borsboom & Fried, 2018), with a regularized default chosen for replicability under the short series that clinical sampling produces.

**Temporal network (VAR).** Each node's value at time *t* is regressed on all nodes at *t-1*. Under the default `regularization="lasso"`, every equation is fit with cross-validated LASSO, so edges shrink to zero unless the data support them; this is sparser and more replicable than fitting a full VAR and thresholding coefficients at an arbitrary cutoff. The `"none"` mode keeps the original unpenalized VAR with BIC lag selection for comparison.

**Contemporaneous network.** Partial correlations among nodes within the same time point, estimated by cross-validated graphical LASSO (ridge-regularized precision matrix as the fallback when there are too few observations).

**Centrality.** Out-strength (sum of outgoing temporal edge weights, self-loops excluded) is the primary clinical metric and defines the keystone. In-strength, contemporaneous strength, and betweenness are also reported. A positive-valence node with negative temporal edges into pathological nodes is flagged as protective.

**Stability** (`run_stability_analysis`). A case-dropping bootstrap yields CS-coefficients for the centrality ordering, and an edge-weight bootstrap yields 95% CIs per edge. The result carries a plain-language confidence tier, because a centrality ranking you cannot trust should not drive a session.

**Stationarity** (`run_stationarity_analysis`). Paired ADF and KPSS tests per node classify each series as stationary, trend-stationary, uncertain, or non-stationary. VAR assumes stationarity, and in treatment that assumption breaks, so the analysis treats a violation as clinical signal: the network may be reorganizing. When more than half the nodes go non-stationary, it points you to the rolling-window analysis.

**Time-varying networks** (`compute_rolling_networks`, `compute_tvvar`). Rolling-window VAR tracks the keystone trajectory, network density, and structural change points over treatment; the kernel-weighted TV-VAR (Bringmann et al., 2017, simplified) gives a smoother coefficient evolution. Declining density reads as the symptom system loosening.

## SenseMaker integration

The `sensemaker` module couples a patient's own account of what drives their state to the statistical model. At each check-in the patient places inside a triad whose three corners map to domains, producing barycentric coordinates that sum to one; those coordinates are the self-model, the VAR keystone is the statistical model, and the gap between them is where the clinical leverage sits.

- **`compute_discrepancy_evolution`** compares the patient's modal driver domain with the keystone domain of the most recent network, then tracks whether alignment rises over treatment. Convergence reads as developing insight: the patient comes to recognize what holds the disorder in place.
- **`compute_signification_node_coupling`** correlates each corner's coordinate with the node values at the same check-in. When domain-matched nodes correlate more strongly than unmatched ones, self-signification is measuring real clinical state rather than noise.
- **`compute_narrative_keystone_analysis`** splits free-text narratives at the median keystone value and contrasts their language, surfacing how the patient writes when the maintaining mechanism is active.

```python
from idionet import (
    compute_signification_node_coupling,
    compute_discrepancy_evolution,
    example_sensemaker_data,
)

sm = example_sensemaker_data(n_obs=60)
coupling = compute_signification_node_coupling(sm["paired"], sm["node_domains"], sm["corner_domains_rich"])
print(coupling["validation"]["validity"])   # -> 'supported'

disc = compute_discrepancy_evolution(sm["significations"], sm["networks"], sm["corner_domains"], sm["node_domains"])
print(disc["summary"])
```

The module takes plain dicts and lists, never database rows; assemble the inputs from whatever store holds the significations, networks, and narratives.

## What this is not

`idionet` estimates networks; it does not diagnose, treat, or decide. A keystone is a hypothesis about a maintaining mechanism, only as trustworthy as the stability diagnostics say it is, and short EMA series can mislead. The defaults warn below 50 observations for a reason.

## Tests

```bash
pytest
```

The suite simulates a VAR process in which one node is built to drive the system, then checks that the engine recovers it as the keystone under both regularization modes, that the protective node is detected, that self-loops are excluded from centrality, and that the stability and stationarity diagnostics run.

## References

- Epskamp, S., Borsboom, D., & Fried, E. I. (2018). Estimating psychological networks and their accuracy. *Behavior Research Methods*, 50, 195–212.
- Bringmann, L. F., et al. (2017). Modeling nonstationary emotion dynamics in dyads using a time-varying vector-autoregressive model. *Multivariate Behavioral Research*.
- Fisher, A. J., Reeves, J. W., Lawyer, G., Medaglia, J. D., & Rubel, J. A. (2017). Exploring the idiographic dynamics of mood and anxiety via network analysis. *Journal of Abnormal Psychology*.

## License

MIT. See [LICENSE](LICENSE).
