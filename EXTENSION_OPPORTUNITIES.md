# Extension opportunities, after reproduction

## What is established

The [pinned official source](https://github.com/FabriDeCastelli/LAMP/tree/69f6eb53316ef19296fce4fd25e0a57cb128c231) implements recurrent graph states, shared conservative channel/graph mixing, learned channel dissipation, and fixed-count Euler updates. The smoke test demonstrates that task loss reaches the dissipation parameters and earlier inputs. A short ChickenPox run demonstrates that the original training pipeline executes.

**Nothing executed here demonstrates selective reuse of reasoning states, invalidation after an edit, reduced computation through reuse, or superiority of adaptive over fixed dissipation.** No new architecture, retention gate, cache, invalidation policy, or benchmark was implemented. The only additions are reproduction and diagnostic scripts.

## Appropriate baselines

Begin with comparisons that answer one question at a time.

| Question | Comparator | Status and interpretation |
|---|---|---|
| Is the forecast useful at all? | Training-only per-node mean; last observed input | Evaluated on ChickenPox. Cheap sanity checks, not published SOTA competitors. Values are in the upstream dataset's transformed units. |
| Is temporal recurrence needed? | Same predictor fed current features only; reset LAMP state every snapshot | Proposed. Resetting state changes the model's available history and must be explicitly labeled. |
| Does graph structure help? | Parameter-budget-aware node-wise GRU/LSTM; spatial-only graph model | Proposed; no supplied node/link grid for these comparisons. |
| Is LAMP competitive with standard recurrent GNNs? | TGCN, DCRNN, GCRN_GRU/LSTM, GCLSTM | Implemented upstream; suitable first neural baselines, not trained here. |
| Do alternative temporal mechanisms help? | A3TGCN, EvolveGCN_H/O, DynGESN | Implemented upstream, with CLC grids. Different state/parameter budgets require care. |
| Is learned dissipation useful? | Fixed positive Gamma at the same initialization; Gamma=0 | Supported directly by upstream options; smoke-checked, not trained as a controlled ablation here. |

The upstream baseline wrappers are in `src/models/baseline/`. TGCN and DCRNN combine graph processing with gated temporal updates. GCRN variants use graph GRU/LSTM cells; LSTM state includes both hidden and cell tensors. EvolveGCN evolves convolution weights and resets an internal weight state. A3TGCN retains a short deque of detached past states for attention. DynGESN uses a reservoir whose output is detached, training its readout instead of all recurrent dynamics. These are meaningful alternatives, but they are not identical training mechanisms with different names.

The repository supplies baseline hyperparameter grids for CLC only. Several baseline wrappers assume node-level readout calls and cannot simply be advertised as tested link predictors. The paper also compares methods not implemented by this repository, particularly for traffic. Reproducing LAMP's entries is distinct from regenerating every baseline in every paper table.

## Is disabling adaptive dissipation a meaningful ablation?

**Yes, and it is already an ablation in the paper and repository.** Use the same upstream model with explicit settings:

| Variant | `dissipation` | `gamma` | `antisymmetric_weights` | What it isolates |
|---|---|---:|---|---|
| Adaptive | `sigmoid` | 0.01 initially | true | Main learned channel coefficients |
| Fixed positive | `fixed` | 0.01 | true | Learning Gamma versus retaining its initial damping |
| Zero Gamma | `fixed` | 0.0 | true | Damping term versus conservative core |
| Unconstrained | `fixed` | 0.0 | false | Joint removal of damping and matrix constraints |
| Unconstrained, beta=0 | `fixed` | 0.0 | false | Also removes K contribution |

Use `paper/clc_ablation.yaml` for exact author configurations and seeds. Setting learned `gamma=0` creates an infinite logit and is not the right ablation. Setting `antisymmetric_weights=false` bypasses Gamma and removes multiple constraints, so it does **not** isolate adaptive dissipation. Setting `beta=0` removes only K, not damping. Setting `L=0` also removes spatial evolution, confounding several effects. Fixed Gamma remains a non-trainable Parameter, not an optimized gate.

The paper's Section 4.1 and Table 3 acknowledge that the conservative parameterization is a major contributor and that adaptive, fixed, and zero-Gamma variants have overlapping variability in several settings. For example, the three-color T200 adaptive result is `0.057 ± 0.015` MSE in Table 2, while zero Gamma is `0.051 ± 0.008` in Table 3. These are **published results, not our measurements**, and do not establish statistical equivalence or superiority from overlap alone. Exact paper seeds differ between adaptive, fixed, and other ablations. A new paired-seed study would be an additional experiment, not an exact replication of those tables.

For a future controlled comparison, keep data, splits, loss, batch resets, epsilon, L, xi, optimizer, stopping rule, shared initial weights and seed list matched; change one factor. Report mean, standard deviation and paired differences across seeds. Give each variant equal model-selection resources in a separately labeled tuned comparison. Test whether conclusions survive reasonable step sizes: removing damping changes Euler's numerical behavior, not just a semantic notion of forgetting. With `xi=2`, the impulse still shrinks historical state even at Gamma=0.

Also examine regularization: the official Adam weight decay acts on the negative dissipation logits and can increase Gamma independently of a task benefit. A “no weight decay on Gamma” condition could separate this effect, but that is a **new optimizer ablation**, not part of the executed work or a silent fix to official training. Save effective Gamma distributions, task-only gradients, and hidden-state norms along with prediction errors. A nonzero gradient proves learnability, not usefulness.

Traffic caution: the separate traffic model does not pass its dissipation/weight-constraint options through to its convolution in this commit. A config-only traffic ablation would be misleading without a separately verified patch.

## Retention and reuse answer different questions

Retention asks whether a state still contains information needed for a later prediction. Reuse asks whether a previously computed state is still valid for a changed problem, so its computation can be skipped. LAMP currently addresses the first through its state dynamics. It recomputes every node's flow for every snapshot and never marks any state as valid, stale, reusable, or dependent on a particular premise.

The graph-independent pieces worth studying are the impulse, skew channel mixing, diagonal damping, and Euler step. Transplanting these pieces into a non-graph recurrent model is technically plausible because they operate on tensors, but effectiveness, stability, interpretability, and compute savings are all untested. Channel coefficients shared across examples cannot directly decide that one fact has been revoked while another remains valid. Information may be distributed across many channels and nodes; reducing one channel can erase both useful and obsolete information.

## A careful path toward edit-aware state reuse

1. **Establish full recomputation as the reference.** Freeze model weights and deterministic inference. Given original and edited input sequences, compute the correct model outputs from scratch for each. This distinguishes “same as model recomputation” from the stronger claim “correct solution to the problem.”
2. **Study exact prefix reuse first.** If an input changes at snapshot t and earlier inputs/graphs and model weights are unchanged, a saved state immediately before t can be reused, followed by recomputation of the suffix. This follows the recurrent dependency structure. It is a proposed experiment; no prefix cache was built here.
3. **Track provenance before claiming local invalidation.** Associate cached states with timestep, node identity, graph, model/checkpoint version, and input versions. Changed node order requires remapping. Changed parameters invalidate all dependent cached states. Without this information, “similar” hidden states are not evidence of validity.
4. **Analyze the dependency neighborhood.** An edge edit changes degrees and normalized weights, potentially affecting messages on other edges touching its endpoints. L inner steps expand influence through multiple hops; subsequent snapshots expand it further. Recompute a conservative dependency closure, including normalization effects, rather than only the edited node. Exact locality depends on all operations; future global normalization or attention would broaden it.
5. **Only then compare approximate reuse.** Thresholding hidden-state changes or damping coefficients would introduce an approximation. Measure how prediction disagreement and error grow with skipped computation. A small numerical change can matter near a classification threshold or in a sensitive reasoning task.

For general reasoning systems, one would still need a defined unit of state (token, graph node, subproblem or constraint), a representation of modifications, and an objective that rewards correct updated answers. LAMP provides none of those choices automatically. Its autoregressive state is not a proof of which logical premises support a conclusion.

## Proposed evaluation, not implemented

Use controlled edits: irrelevant feature changes, changes to a task-relevant early input, edge additions/deletions, a revoked observation, and later evidence contradicting earlier evidence. Include no-edit and full-reset controls. Hold out edit types or edit locations to avoid rewarding memorized perturbations. For a logical-reasoning extension, establish explicit ground truth for the revised task rather than equating closeness to old outputs with correctness.

Compare full recomputation, exact prefix reuse, conservative dependency-based recomputation, and only later approximate learned reuse. Report:

- Updated-task error/accuracy and disagreement with full recomputation.
- Correctness on changed dependencies and preservation of unaffected outputs.
- Total wall time including cache lookup, invalidation, and bookkeeping; actual node/layer operations skipped.
- Peak RAM/VRAM and cache storage, including full retained state history.
- Error versus edit size, location, temporal distance and sequence length.
- Detection of stale states: false reuse and unnecessary invalidation rates, where dependency ground truth is available.

Do not infer compute savings from larger retained-state norms, fewer forgotten features, or smaller Gamma. Reuse must save measured work while preserving the intended output behavior. The next research milestone should be a faithful multi-seed LAMP/ablation reproduction, followed by a minimal prefix-reuse *evaluation*, before proposing a new architecture.
