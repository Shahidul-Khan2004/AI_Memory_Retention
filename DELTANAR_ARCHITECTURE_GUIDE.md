# DeltaNAR architecture and hidden-state reuse audit

Audit date: 14 December 2026, Asia/Dhaka. **The released core model reuses previous solutions as input features and decoder biases. It does not persist or reload a previous problem's node-round hidden trajectory.** Its hidden vectors persist between rounds within a forward call. Those are different mechanisms.

Evidence labels throughout these reports:

- **SOURCE:** verified in the pinned checkout or an explicitly identified primary paper.
- **EXECUTED:** checked by code during this investigation; raw results are retained.
- **HYPOTHESIS / PROPOSED:** not established by a trained neural experiment.
- **UPSTREAM RECORD:** an existing result artifact, not a rerun of its model.

## 1. Provenance and scope

The repository was newly cloned into `upstream/Delta-NAR` and detached at **`20a99bb721fcbf668783dc3326ce397b6e83aef1`**, the full SHA embedded in row 10 of the supplied Evidence Matrix and the short SHA requested on review page 15. Commit subject: “Audit old node and graph accuracy gaps with fallback outcomes”; author/commit date: 3 November 2026, +0800. This is the report's version, not an assumption about current main.

[Pinned repository](https://github.com/AndyShan11/Delta-NAR/tree/20a99bb721fcbf668783dc3326ce397b6e83aef1). The working tree remains clean. Original Findings files, the LAMP checkout and previous result files were preserved. Source hashes are in [provenance.json](/mnt/shared/Code/AI_Memory_Retention/research/interaction_retention/results/provenance.json).

**EXECUTED:** all 16 released oracle/dataset tests passed: 5 dynamic SSSP, 2 bottleneck, 3 SSSP dataset, 3 MST and 3 MST dataset. This verifies these checks, not the paper's trained accuracy. [Raw test log](/mnt/shared/Code/AI_Memory_Retention/research/interaction_retention/results/upstream_tests.json).

The core audit covers model, collation, dataset/oracle generation, ordinary and repair-focused losses, ablation configuration, noisy-history training and rollout. It also examines the repository's later `reuse-study` exports. Several implementation files named in those exports (`expanded.py`, `formal_eval.py`, `resumable.py`, `stabilized.py`, `focused_reuse/core.py`) are not present in this checkout. Statements about those branches are limited to saved artifacts, not verified executable source. No claim is made that every auxiliary or vendored model has been exhaustively audited.

## 2. What enters and leaves the model

**SOURCE:** a dataset example is an edit transition with the post-edit graph, an old exact solution, edit endpoints/type, and new exact supervision. `make_episode` obtains `g_prev` and `pred_prev` from DynamicSSSP, applies the edit, then records new distances, predecessors and affected nodes. These are oracle-history examples. [dataset.py, lines 38–84](https://github.com/AndyShan11/Delta-NAR/blob/20a99bb721fcbf668783dc3326ce397b6e83aef1/src/dataset.py#L38).

| Object | Shape / meaning | Used by the forward computation? |
|---|---|---|
| `W`, `A` | B × n × n; edited weights and edge existence | Yes |
| `g_prev` | B × n; prior distances divided by scale | Yes, unless `use_prev=False` |
| `prev_tree` | B × n × n; prior predecessor edges | Yes, in edge encoding and copy bias |
| `is_src`, `is_du`, `is_dv` | B × n; source and edited endpoint flags | Yes; edit flags can be disabled |
| `delta_edge`, `delta_type` | B × n × n, and × 3 | Yes; weight/add/delete indicators |
| `g_next`, `pred_next`, `reach_next`, `affected` | Supervision/evaluation fields | No in `forward`; yes in losses/metrics |
| Previous hidden trace | No input field | Not supported by the released interface |

The default scale is `n*10`; infinity is replaced by scale and thus becomes 1.0 after normalization. `W` itself is not divided by this scale. Weight increases and decreases share the `weight` type. Collation does not encode signed old-to-new weight difference: it retains endpoint/type flags and the new weight. A proposed controller's signed-delta feature would therefore be an additional feature, not the existing representation. [model.py, lines 25–83](https://github.com/AndyShan11/Delta-NAR/blob/20a99bb721fcbf668783dc3326ce397b6e83aef1/src/model.py#L25).

For SSSP the output is `(g_pred, predecessor_scores, affected_logit)`. Copy safety, if enabled, is stored in `last_copy_safe_logit`; this diagnostic attribute is overwritten on each call and is not fed into the next call. Neither final hidden state nor a hidden trajectory is returned.

## 3. Execution, in order

**SOURCE:** [model.py, lines 126–206](https://github.com/AndyShan11/Delta-NAR/blob/20a99bb721fcbf668783dc3326ce397b6e83aef1/src/model.py#L126).

1. **Re-encode.** `node_enc` maps `[g_prev, is_src, is_du, is_dv]` to `h⁰ ∈ R^(B×n×H)`. Optional task embeddings are added. `edge_enc` maps seven edge features to a fixed `he ∈ R^(B×n×n×H)`. There is no lookup of old neural states.
2. **Message generation.** At round t, broadcast every sender state over all destinations and evaluate a two-layer ReLU MLP on `[h_u, he_uv]`. This evaluates **all n² pairs**, including nonedges, before masking.
3. **Aggregation.** Mask nonedges and take channelwise min and, by default, max over senders. Nodes without incoming edges get zero aggregates. Optional attention and triplet variants differ. Despite the “min-plus” comments, the learned message/update MLPs are not an exact scalar Bellman–Ford recurrence; they need not preserve its monotonicity or theorem.
4. **Proposed update.** A second MLP consumes `[h_v, aggregate_min, aggregate_max]` for every node.
5. **Within-call gate.** `g = sigmoid(gate(h_new))`; replace h with `g*h_new + (1-g)*h`. This mixes the current round proposal and **the preceding round's current-call state**. It does not select a state from the old problem. All messages and proposed updates have already executed.
6. **Decode.** After T rounds, final h feeds the distance, affected-region and optional copy-safe heads. Pairwise predecessor scoring also runs densely. T defaults to n (`self.steps or n`), with explicit overrides in experiments.

This supplies an addressable intermediate state `h[v,t]`, but the release neither materializes it as a trace nor exposes cross-edit reuse. The proposed intervention must occur **after the soft gate**, before the next round reads h. Capturing `upd` alone captures a proposal, not the actual propagated state.

## 4. Three gates that must not be conflated

| Mechanism | Inputs and training signal | Actual effect |
|---|---|---|
| `gate` | Current `h_new`, receives gradients through task losses | Soft carry/update within the current solve |
| `affected_dec` | Final h; BCE on dynamic-oracle affected label | Predicts affected region and, by default, controls decoder copy bias |
| `copy_safe_dec` | Final h; optional separate BCE in repair script | Alternative predictor for decoder copy bias |

The recurrent `gate` and final `affected_dec` are **different parameterized layers**. The source comment “shared gate target” does not make their logits identical. Affected BCE supervises the final head, with indirect gradient effects on the recurrent processor.

The affected target is the set of unique nodes in the dynamic oracle's **recorded queue-pop trajectory**, not an intervention harm label. The docstring loosely says “entered the queue”; executable construction is `{step['node'] for step in record}`. It is also not a node-round mask. [dynamic_sssp.py, lines 96–161](https://github.com/AndyShan11/Delta-NAR/blob/20a99bb721fcbf668783dc3326ce397b6e83aef1/src/dynamic_sssp.py#L96).

SSSP copying adds a soft bias to the old predecessor's logit:

`score[v,u] += copy_scale * stay[v] * prev_tree[u,v]`

Default `stay = sigmoid(-affected_logit - margin)`; optional `stay = sigmoid(copy_safe_logit - margin)`. Default copy scale is 5.0. This is neither guaranteed literal copying nor a pre-message execution mask. `g_pred` is decoded freshly; the core forward does not hard-copy old scalar distances. MST uses an endpoint-product stay factor on edge-membership logits, which is already a rudimentary joint endpoint dependence, although not a hidden-mask risk model.

`use_copy_safe_gate=False` by default. The named `DeltaNAR` configuration enables previous solution, edit and recurrent gate; it does **not** automatically enable the separate copy-safe head. The named `Naive-d` disables both recurrent gating and explicit copy bias, while `no-copy` retains the recurrent gate. [experiments.py, lines 28–37](https://github.com/AndyShan11/Delta-NAR/blob/20a99bb721fcbf668783dc3326ce397b6e83aef1/experiments.py#L28).

## 5. Does the loss already model joint reuse harm?

**SOURCE:** the ordinary SSSP objective is distance MSE + predecessor CE + affected BCE, with affected positive weight 10. It has no sampled retained hidden mask S, no paired singleton/group replay target, no explicit pairwise harm term, and no executed-work penalty. [model.py, lines 209–225](https://github.com/AndyShan11/Delta-NAR/blob/20a99bb721fcbf668783dc3326ce397b6e83aef1/src/model.py#L209).

The repair objective adds CE restricted to changed-output nodes, CE restricted to copy-critical nodes, and optional copy-safe BCE. Its label checks the old predecessor edge against **new oracle distances**, using `d_new[parent]+w ≈ d_new[node]` for SSSP or the bottleneck analogue. It is not measured by injecting an old hidden state, and it is not conditional on other selected output records. [diagnose_repair_loss.py, lines 33–112](https://github.com/AndyShan11/Delta-NAR/blob/20a99bb721fcbf668783dc3326ce397b6e83aef1/diagnose_repair_loss.py#L33).

**Qualification:** additive supervised losses do not imply independent predictions or absence of learned interactions. Message passing contextualizes h, shared parameters couple the task, soft copy bias participates in task loss, and MST copying uses both endpoints. End-to-end training may already learn enough coordination. The defensible statement is **no explicit mask-conditioned hidden-reuse objective found in these audited paths**, not “DeltaNAR cannot model interactions.”

Noisy-history training corrupts previous-solution inputs and retains repair/copy-safe training. Its SSSP rollout feeds back predicted distances and predecessor argmaxes; the next `model(b)` still starts by encoding features. It does not feed back cached neural activations. [self-correction script, lines 173–239](https://github.com/AndyShan11/Delta-NAR/blob/20a99bb721fcbf668783dc3326ce397b6e83aef1/train_c43_self_correction_checkpointed.py#L173).

## 6. Important contrary evidence in the later exports

**UPSTREAM RECORD:** `reuse-study/methods/figure_source.json` describes literal output mixing after a dense neural prefix, an input-only certificate, continuation, and fallback. Accepted continuation calls `advance(h, ctx, 8)` on the **same current edited solve's pre-mixing hidden state**. That retains an intermediate computation within that session; it does not inject node-round vectors from a prior problem. It also does not encode the mixed old/new output into h. These details prevent the overbroad claim that no part of the repository ever continues a hidden computation. [Saved method record](https://github.com/AndyShan11/Delta-NAR/blob/20a99bb721fcbf668783dc3326ce397b6e83aef1/reuse-study/methods/figure_source.json).

**EXECUTED, offline:** independently reconstructed widest-path values and followed every saved predecessor path in the n=128 dependency example. Old output is wrong at nodes 33, 11 and 16. Changing only node 33's predecessor from 50 to 72 makes all three valid. Rolling it back makes nodes 11 and 16 wrong while their copied records remain unchanged. Every saved full-path validity label matched the independent check. [Audit result](/mnt/shared/Code/AI_Memory_Retention/research/interaction_retention/results/saved_dependency_case_audit.json).

This is direct prior evidence that output reuse safety depends on repairs elsewhere. It is not the exact singleton-safe/group-harmful hidden-state experiment, but it sharply narrows novelty. No new neural inference was performed to reproduce this saved case.

## 7. Metrics and semantic hazards

The core `evaluate` primarily assesses predecessor agreement or local edge validity using true distances. `node_acc_v` is not accuracy of `g_pred`. `graph_acc_v` is the conjunction of those local checks. For positive-weight SSSP, exact local tightness of every reachable non-source predecessor rules out cycles by strict distance descent, but scalar predictions and unreachable outputs still need separate checks. Bottleneck paths can have equal-value cycles, so local tightness does not by itself certify rooted whole paths. Fractional edits also make the fixed 0.5 tolerance consequential. [model.py, lines 229–263](https://github.com/AndyShan11/Delta-NAR/blob/20a99bb721fcbf668783dc3326ce397b6e83aef1/src/model.py#L229).

A retention experiment must evaluate the entire requested answer against an exact oracle, including source, reachability, path rootedness/acyclicity, and scalar values where those are claimed. Accept equivalent optimal predecessors rather than requiring an arbitrary tie break. The later full-state exports recognize part of this distinction.

## 8. Capturing and injecting actual hidden states: engineering result

**EXECUTED:** [hidden_state_probe.py](/mnt/shared/Code/AI_Memory_Retention/research/interaction_retention/hidden_state_probe.py) instruments an in-memory AST copy of the pinned forward function. It leaves the upstream source and all weights unchanged. The dense instrumented function captures h⁰ and each post-gate hᵗ, then optionally replaces selected rows with old hᵗ. A separate batch-one min/max processor gathers only real edges entering fresh destinations and skips retained row updates. Encoder and decoder stay unchanged and dense.

Three **randomly initialized, untrained** seeds used n=8, H=16, T=4, CPU FP32. An actual neural trace was captured on one graph input; a single edge weight was then changed while holding previous-solution features and other context fixed. Twelve internal slots were retained, with round zero/final round fresh.

- Original forward versus instrumentation: exact output equality for all three seeds.
- Fresh-cache/no-op injection: exact equality.
- Every selected cached vector was inserted exactly; upstream parameters unchanged.
- Dense versus sparse injected replay: exact output and trace equality in these tests.
- Dense message MLP: 256 pair rows; dense update MLP: 32 node rows.
- Sparse retained replay: 31–37 real-edge message rows and 20 node updates.
- Changing label-only fields did not affect forward outputs; prior calls did not affect subsequent outputs.

[Full engineering results](/mnt/shared/Code/AI_Memory_Retention/research/interaction_retention/results/hidden_state_probe.json) include an all-fresh sparse control: reductions due to ignoring nonedges must be distinguished from reductions due to retention. The test shows intervention feasibility and real omission of selected processor work. It does **not** show trained correctness, useful interaction frequency, or latency improvement. Attention, triplet and multi-example sparse execution are outside this adapter's supported scope.

Cache cost is O(TnH): retaining 11 internal FP32 rounds at n=48,H=48 uses 101,376 bytes (99 KiB), before metadata. Twelve rounds use 108 KiB; including h⁰ and final h¹² uses 117 KiB. Store model/version, node identity, round, graph/edit history, dtype and feature-normalization provenance with each cache.

**Conclusion:** hidden-state intervention is straightforward; useful, accurate, faster cross-edit hidden reuse remains untested. See [NEURAL_POC_DESIGN.md](/mnt/shared/Code/AI_Memory_Retention/NEURAL_POC_DESIGN.md).
