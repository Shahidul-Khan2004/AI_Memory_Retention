# Novelty stress test: interaction-aware retention after an edit

14 December 2026. **The broad novelty claim fails. The narrow neural hypothesis remains open, and our new controls reduce the current case for a learned joint selector.**

The existence of interactions between interventions, learned reuse decisions, dependence-aware repair, and quality–compute optimization are established themes. The defensible question is whether **a cheap policy, operating before skipped work, improves whole-answer correctness by modeling the joint risk of retaining actual intermediate neural states from a previously solved version of a problem**, beyond solution-only memory and strong structural/iterative controls.

This is a conditional research hypothesis, not a verified absence-of-prior-work claim. Source-code verification, newly executed experiments, primary-paper statements and upstream saved records are distinguished below. No trained neural retention result was produced.

## 1. Claim-by-claim verdict

| Proposed claim | Evidence against it | Verdict / remaining test |
|---|---|---|
| First neural system deciding what to retain after a graph edit | DeltaNAR already learns affected and copy-safe signals from old solutions and edited graphs | Reject |
| First use of dependencies to repair a completed computation | Classical change propagation and shortest-path repair; InterLat's descendant replay | Reject |
| First finding that separately safe components can interact | Activation-patching literature analyzes conditional, pairwise and higher-order effects | Reject as a broad novelty claim |
| First interaction-aware cache selection | CoKV explicitly models cooperative contributions; CacheWeave uses iterative interaction-sensitive utility; CARVE repairs chunk pairs | Reject broadly |
| DeltaNAR cannot represent interactions | Contextual message passing, task gradients, endpoint-product MST copying and saved output-dependency case | Reject |
| DeltaNAR explicitly trains on cross-edit node-round hidden-mask harm | No such objective or cache interface found in audited core/repair/rollout code | Not supported by this pinned implementation; not proof about all later systems |
| Joint hidden reuse harm occurs in learned reasoning states | Scalar reproduction and untrained engineering checks do not establish learned correctness failures | Open; first neural experiment required |
| Joint selection beats independent selection | Exact small-pool oracle beats one singleton tie order at k=4 | Only a diagnostic result; oracle knowledge is privileged |
| Learned joint selection beats simple controls | Locality and dependency spread equal the oracle at k=4 | Unsupported; immediate falsification pressure |
| Hidden reuse improves end-to-end compute | Sparse engineering checks skip updates, but no trained accuracy/latency frontier | Open |

## 2. DeltaNAR is more than an independent-scoring straw man

**SOURCE:** at commit `20a99bb721fcbf668783dc3326ce397b6e83aef1`, ordinary training uses distance MSE, pointer CE and affected BCE. Repair training adds changed-node/copy-critical CE and optional local copy-safety BCE. There is no mask-conditioned hidden-state intervention label, explicit interaction regularizer or online fixed-cardinality hidden-cache selector in those audited paths. See [architecture guide](/mnt/shared/Code/AI_Memory_Retention/DELTANAR_ARCHITECTURE_GUIDE.md) for precise source links.

Nevertheless, learned h depends on neighbors and repeated message passing. Per-node outputs can depend jointly on the graph and old solution even when the loss sums over nodes. A final-task loss can implicitly reward coordinated representations. “Independent copy-safe head” describes a separate output head, not a proof of statistical or functional independence.

**UPSTREAM RECORD + independent offline verification:** the n=128 bottleneck example repairs predecessor 33, thereby restoring validity of unchanged copied records at 11 and 16. Reverting 33 breaks those copies. This already shows context-dependent reuse safety at the **solution-witness level**. Our exact path audit reproduced all labels without running the network. It is not the same intervention as a group of individually harmless cached hidden vectors, but an introduction that ignores it would overstate novelty. [Saved original case](https://github.com/AndyShan11/Delta-NAR/blob/20a99bb721fcbf668783dc3326ce397b6e83aef1/reuse-study/dependencies/case_data.json).

Later saved methods also include certificates, fallback and continuation of the current neural session. Their referenced source modules are absent from this checkout, so those features are supported by exports rather than runnable code verification. The continuation evidence narrows a “no intermediate retention anywhere” claim, while not demonstrating old-problem hidden-trace injection.

## 3. Primary-paper checks that most threaten the proposal

These are inspected primary sources, not reproductions of their experiments. Publication acceptance and headline performance are not inferred from a preprint URL. The full supplied 50-row matrix was read; only the following targeted subset was independently revisited for this investigation.

**CacheWeave — closest objective/selection challenge.** Section 3.3 uses an oracle based on the full-context answer and KV differences. It greedily selects in rounds, recomputes the chosen tokens, and re-linearizes utility to account for interactions. Section 4.2 distills oracle block rankings into a selector on a frozen adapted backbone. Its online score uses cached block features and question states; the described score is not explicitly conditioned on a proposed retention mask. The distinction from our proposal is therefore a particular conditional-risk target and edited solver-trace setting, not the invention of interaction-sensitive supervision or learned recomputation. Compare against this iterative/distilled approach before claiming a new controller. [CacheWeave §§3.3, 4.1–4.2](https://arxiv.org/html/2611.01735v1).

**The Curse of Multiple Mediators — strongest phenomenon challenge.** The paper analyzes how activation effects depend on other components, including pairwise and higher-order interactions and failures of isolated ranking. It explicitly discusses compensating backup mechanisms. An isolated-pass/group-fail neural example would be a task-specific instance of a known intervention issue unless tied to useful executable reuse decisions. Our simple finite-difference statistic is a diagnostic, not a claim to have introduced causal mediation methodology. [Primary manuscript §§3–5](https://arxiv.org/html/2606.27510v1).

**Contiguity, Not Importance — strongest simple-control challenge.** This edited-KV study compares policies at matched recomputation budgets. Its important distinction is that importing clean activations and recomputing with stale parents are different interventions; contiguous repair can outperform scattered importance ranks. Our replay must actually consume mixed parents, and locality/block policies are mandatory competitors. This investigation's scalar results reinforce that objection. [Primary manuscript, “The repair interface” and results](https://arxiv.org/html/2609.17983v1).

**CoKV — earlier interaction-aware cache allocation.** Its stated motivation is that independent head importance misses cooperative contributions; it uses a cooperative-game formulation for KV budget allocation. It is not an externally edited node-round trace experiment, but it defeats a generic “first interaction-aware memory policy” claim. [Primary arXiv record](https://arxiv.org/abs/2502.17501).

**CARVE — grouped repair is already explicit.** Its planner selects query-relevant chunk pairs using an entity–chunk graph and a global repair budget, then repairs cross-chunk interactions. The inspected planner ranks pair scores; it is not evidence of exact global subset optimization. Still, replacing independent tokens with groups or using a graph-informed planner is insufficient novelty. [Primary manuscript §§3.2, 4.1–4.3](https://arxiv.org/html/2612.01288v1).

**InterLat — completed-workspace edit semantics.** The primary abstract specifies explicit node values bound by a dependency graph and descendant re-execution after edits. It already occupies the post-solve repair setting. Hidden-state policies must be compared to exact dependency replay and should not claim to originate editable reasoning workspaces. Only its abstract-level mechanism was independently checked here; the supplied review's detailed performance figures were not rerun. [Primary arXiv record](https://arxiv.org/abs/2612.07510).

The supplied review also identifies PatchKV, Eventful Transformers, Déjà Vu, Learning-to-Cache, classical LPA*/adaptive functional programming, and additional recent cache-repair papers. These remain relevant comparator leads. Eventful Transformers' primary record was opened; the Déjà Vu PDF endpoint failed in this session. Detailed claims from those entries should retain the supplied review's evidence status, not be presented as independently reproduced or fully re-audited here. This is a targeted adversarial check, not an exhaustive systematic review through the date cutoff.

## 4. What the newly executed experiments do to the gap

**Support:** unchanged supplied scripts reproduce the four-node example and 122/1,000 paired decrease failures. An independent recurrence and oracle reproduce T=12. In the matched-size extension, 44 of 265 eligible decrease cases contain a harmful pair drawn from individually safe changed slots. A concrete same-round pair is saved. Thus variable maximal-mask size is not the entire explanation.

**Negative evidence:** at k=4, singleton ranking fails on 6/238 eligible cases, while locality, dependency spread and the exhaustive joint oracle all fail on zero. Under uniform tie-breaking, the exact expected error is only 2.05%. This does not demonstrate a learned group policy's marginal value. A deterministic time-cone control also attains zero decrease failures through 50% retention in the all-slot panel; it fails badly on increases once it must go beyond its certified safe region. The direction and budget matter.

**Alternative explanation:** a finite unrolling deadline and blocked recovery routes explain the scalar interaction. Five rounds repair the four-node example that fails at four. In the paired maximal-mask experiment, raising T adds more retained slots, so persistence at T=16 does not show that a *fixed* stale mask remains harmful with more recovery time.

**Negative theorem:** safe old-distance clamps compose for pure weight increases in exact min-plus arithmetic. This is a substantial domain-specific boundary. A neural claim must not import the observed decrease/increase asymmetry without testing it.

**Engineering only:** untrained DeltaNAR permits exact trace capture/injection and matching dense/sparse processor replay. This establishes instrumentation, not hidden-state interaction frequency in a competent learned solver. [Executed validation](/mnt/shared/Code/AI_Memory_Retention/SYMBOLIC_EXPERIMENT_VALIDATION.md).

## 5. Experiments that would invalidate or shrink the proposed contribution

| Failure condition | Consequence |
|---|---|
| No joint harms in a reliable learned model, with adequate eligible cases and fixed k | Scalar mechanism has not transferred in that regime; report the bounded negative result |
| Harms occur only when the fresh solve is already wrong | Not evidence of correctness lost through reuse |
| Only oracle-filtered candidates or exhaustive test-label search show a benefit | A diagnostic exists; deployment value is unestablished |
| Locality, contiguous replay, dependency cones or adaptive-depth repair match the controller | Drop the specialized learned selector claim |
| Direct end-to-end gating or iterative utility distillation matches it at equal capacity/teacher calls | Conditional-risk supervision has no demonstrated incremental value |
| Previous solutions alone match hidden-cache gains | Additional hidden memory is unnecessary for this setting |
| Tiny extra depth fixes failures more cheaply | Prefer adaptive computation; narrow the claim to strict deadlines |
| Dense masks “save FLOPs” only on paper; packing/verification/fallback erase timing gains | Withdraw acceleration; report an intervention diagnostic only |
| Apparent success depends on fresh traces, truth, or scores available only after the skipped work | Leakage invalidates a pre-execution retention claim |
| A prior selector already covers the same edited hidden-mask target and fair controls | Contribution must be empirical replication, an improved mechanism, or a useful negative result |

## 6. Defensible project statement now

**Provisional:** “We test whether interaction-sensitive retention of cached node-round activations improves whole-answer correctness at fixed executed work after graph edits, beyond previous-solution reuse, dependency/locality rules, and iterative or end-to-end gating.”

Do not currently claim that this phenomenon is new, that a learned selector is necessary, that DeltaNAR ignores dependencies, that hidden reuse accelerates reasoning, or that the policy transfers across tasks/architectures. The minimal next step is a small frozen-model intervention study; controller training comes only after that study exposes headroom over simple controls. [Neural proof-of-concept design](/mnt/shared/Code/AI_Memory_Retention/NEURAL_POC_DESIGN.md).
