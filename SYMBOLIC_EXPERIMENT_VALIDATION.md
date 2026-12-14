# Symbolic experiment validation and matched-mask stress test

14 December 2026. **The supplied counterexample and both JSON results reproduce exactly. Joint failures also exist at fixed two-slot masks. However, deterministic controls match the joint oracle in the small-pool policy comparison.** The experiments support noncompositional singleton safety, not a learned-policy advantage or a neural speedup.

All new code/results live under `research/interaction_retention`; supplied scripts and results were not modified. No model was trained.

## 1. Exact reproduction of supplied experiments

**EXECUTED:** ran the supplied scripts unchanged with CPython 3.14.4 and compared parsed JSON to the supplied outputs. Both comparisons are true, despite the kit's stated Python 3.12.16 environment. [Comparison record](/mnt/shared/Code/AI_Memory_Retention/research/interaction_retention/results/reproduction_comparison.json).

| Discovery stratum | Included / attempted | Joint failures | Single-round joint failures | Unchanged final answer, changed intermediate trace |
|---|---:|---:|---:|---:|
| n=24, uniform | 500/500 | 47 | 47 | 31 |
| n=24, tight-edge increase | 500/500 | 0 | 0 | 18 |
| n=48, uniform | 500/500 | 59 | 59 | 33 |
| n=48, tight-edge increase | 500/500 | 0 | 0 | 24 |

The 106 uniform failures are all decreases. Uniform edit directions are not matched: decreases require an old weight above one, edit magnitudes differ, and the discovery tight-increase regime shares base graphs with uniform edits. These rows should not be treated as independent evidence about direction.

| Paired horizon | n=24 included | n=48 included | Decrease failures, pooled | Increase failures, pooled |
|---|---:|---:|---:|---:|
| T=8 | 500 | 494 | 121/994 | 0/994 |
| T=12 | 500 | 500 | 122/1,000 | 0/1,000 |
| T=16 | 500 | 500 | 122/1,000 | 0/1,000 |

At T=12, decreases change 224/1,000 final vectors; increases change 188/1,000. Failures split 54/500 and 68/500 across n=24 and 48. Directions use the same graph, edge and unit magnitude. Horizons reuse the same base graphs; they are **not 3,000 independent samples**. Unchanged answers and empty masks remain in denominators. Six unconverged n=48 pairs are excluded at T=8, with no exclusions at T=12/16.

[Reproduced audit](/mnt/shared/Code/AI_Memory_Retention/research/interaction_retention/results/audit.reproduced.json) · [Reproduced paired study](/mnt/shared/Code/AI_Memory_Retention/research/interaction_retention/results/paired.reproduced.json).

## 2. Independent implementation and exact intervention semantics

**EXECUTED:** [symbolic_validation.py](/mnt/shared/Code/AI_Memory_Retention/research/interaction_retention/symbolic_validation.py) implements the recurrence destination-by-destination and uses a separate O(n²) settled-set Dijkstra oracle. It imports only graph sampling for identical inputs; it does not call the supplied experiment or harm-labeling functions. It cross-checks complete clean traces against the supplied edge-scan implementation and both oracles on every included T=12 pair. The independently reconstructed maximal-mask result is again 122 decreases, zero increases.

For incoming edges u→v, the clean recurrence is:

`d_t(v) = min(d_(t-1)(v), min_u[d_(t-1)(u) + w'(u,v)])`.

The mixed recurrence uses `d_old_t(v)` instead whenever `(t,v)` is retained. All nonretained updates read the **mixed previous round**, not a clean reference trajectory. Round zero and final round are never retained. The new implementation bypasses selected scalar updates rather than calculating and then overwriting them; this is equivalent to the supplied post-update clamp because the schedule is synchronous.

“Harmless” means the entire final distance vector equals Dijkstra under an isolated intervention, at the specified T. It does not mean the old value equals the new value or that the internal trace is correct.

## 3. Four-node counterexample

**EXECUTED independently:** A→B changes 5→1; B→C=C→D=1. Source A=0. Old B is 5. T=4, clamps applied after the indicated round.

| Retained B rounds | Round 1 (B,C,D) | Round 2 | Round 3 | Round 4 |
|---|---|---|---|---|
| None | 1,∞,∞ | 1,2,∞ | 1,2,3 | 1,2,3 |
| 1 only | 5,∞,∞ | 1,6,∞ | 1,2,7 | 1,2,3 |
| 2 only | 1,∞,∞ | 5,2,∞ | 1,2,3 | 1,2,3 |
| 1 and 2 | 5,∞,∞ | 5,6,∞ | 1,6,7 | **1,2,7** |

With zero-one whole-vector loss, L(∅)=L({B₁})=L({B₂})=0 while L({B₁,B₂})=1. The pairwise finite difference is 1. A fifth fresh round repairs the combined case. This is a fixed-deadline effect, not permanently corrupted exact arithmetic.

**Additional fixed-size witness:** n=24, seed **2405004**, edge 4→5 changes 3→2, T=12. Retain `(round 11,node 5)` and `(round 11,node 6)`, whose old values are 20 and 31. Each singleton produces the correct final vector. Together node 6 ends at 31 rather than 30. Thus the effect also occurs **within one round** and is not restricted to repeatedly clamping the same node. [Complete witness](/mnt/shared/Code/AI_Memory_Retention/research/interaction_retention/results/fixed_size_witness.json).

## 4. Matched-size policy experiment

**EXECUTED:** same 1,000 paired base graphs, T=12. For each direction, first collect all **numerically changed, individually harmless** internal slots. Shuffle with fixed seed `base_seed+761`, retain at most 12 candidates, and use exactly this pool for every policy. Pool construction never sees joint outcomes. For each feasible k∈{1,2,4}, enumerate every size-k subset.

Policies:

| Policy | Definition | Privileged information |
|---|---|---|
| Independent | Rank exact singleton whole-answer harm; all candidates tie at zero; use fixed shuffled order | Singleton oracle and filtered pool |
| Uniform random | Exact expected failure over all size-k subsets; no Monte Carlo error | Filtered pool only |
| Locality | Retain nodes farthest in undirected hops from either edited endpoint; ties by round then node | Filtered pool; graph and edit |
| Dependency spread | Greedily minimize the number of selected ancestor/descendant relations in the time-unrolled graph; ties by round/node | Filtered pool; directed graph and schedule |
| Joint oracle | Enumerate all size-k masks and choose minimum actual whole-answer error | All joint outcomes and oracle |

A relation exists from `(r,i)` to `(q,j)` when r<q and directed hop distance i→j is at most q−r, allowing self-carry. This is a heuristic to spread retained slots, not a safety certificate. Same-round slots may share downstream descendants even though neither is an ancestor of the other.

**Decrease results; each row has the same eligible cases and k for every policy:**

| k | Eligible / 1,000 edits | Cases with any harmful size-k mask | Enumerated masks | Independent failures | Random expected failures | Locality | Dependency spread | Joint oracle |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 298 | 0 | 2,558 | 0 | 0 | 0 | 0 | 0 |
| 2 | 265 | 44 | 12,107 | 0 | 0.7424 | 0 | 0 | 0 |
| 4 | 238 | 52 | 77,064 | 6 | 4.8707 | 0 | 0 | 0 |

“Random expected failures” sums per-instance probabilities; fractional counts are intentional. Its k=2 mean error is **0.2802%** and k=4 mean error **2.0465%** among eligible cases. Independent k=4 error is **2.5210%**. All six failures are n=48 (6/125); n=24 has 0/113. The tie rule matters; this is not six failures caused by an inaccurately trained predictor.

For increases, all policies and all enumerated masks have zero failures: eligible cases are 157, 94 and 35 at k=1,2,4. No eligible case in either direction has every size-k mask harmful; a safe mask always exists in these capped pools.

**Interpretation:** existence survives strict cardinality matching, including pairs. But independent selection is not necessarily wrong merely because harmful pairs exist: its fixed k=2 choices all succeed. Locality and dependency spread match the best joint oracle at k=4. There is **no observed advantage over those simple controls**, and no basis for claiming a learned joint selector is needed. The pool is oracle-filtered, excludes ineligible edits, and is capped; the comparison is a diagnostic ceiling, not a deployable policy evaluation. All selectors in this panel benefit from that pool, including the nominally structural controls.

## 5. All-slot controls without oracle-filtered candidates

**EXECUTED:** a second panel uses all `(T−1)n` internal slots: 264 for n=24, 528 for n=48. Retention sizes are floor(fraction×slots). Random, independent, locality and dependency controls receive exactly the same k per instance. Independent singleton ranking uses the exact labels, including zero harm for unchanged slots; the other three use no fresh values or truth to select.

The deterministic **dependency-cone** policy first retains slots outside the edit's structural influence cone. An edited edge into v can influence v at round 1 and a node i no earlier than `1+directed_hops(v,i)`. Retaining only slots outside that cone is provably safe under this recurrence, and the complete outside-cone mask was tested on every instance. If k exceeds that capacity, the policy fills from inside the cone, in increasing propagation slack and lexicographic order. **That forced-fill policy is a heuristic, no longer a guarantee.** At 10% every graph has enough certified slots; at 30/50/80% none does.

| Retained fraction | k at n=24 / n=48 | Decrease failures: random / independent / locality / cone | Increase failures: random / independent / locality / cone |
|---|---|---|---|
| 10% | 26 / 52 | 6 / 6 / 2 / 0 | 150 / 0 / 10 / 0 |
| 30% | 79 / 158 | 37 / 37 / 4 / 0 | 186 / 0 / 39 / 39 |
| 50% | 132 / 264 | 79 / 79 / 13 / 0 | 188 / 2 / 48 / 139 |
| 80% | 211 / 422 | 108 / 108 / 30 / 7 | 188 / 15 / 86 / 188 |

Each entry is out of **1,000 edits of that sign**. At T=12 every changed decrease slot passes the singleton test in this cohort, so independent ranking and random choose the same masks. Increases demonstrate a serious counterweight: the dependency heuristic performs poorly once forced into unsafe regions, while exact singleton risk is highly informative. Independent increase failures at high k occur because the requested mask exhausts safe slots and includes individually harmful ones; they do not contradict safe-set composition.

The joint oracle is intentionally confined to the ≤12-candidate panel; no exhaustive global optimum over 264/528 slots is claimed. The two panels answer different questions and must not be combined into a single policy leaderboard.

## 6. One-sided theorem and its boundary

**Verified mathematical argument, not a novel-priority claim:** with only edge-weight increases, old bounded-hop distances are no greater than clean edited distances. By induction every mixed trajectory also remains no greater than clean. Suppose a final distance is too small. Trace a minimizing dependency backwards through min-plus transitions to the **last clamped slot**. With only that clamp, the same suffix path remains available, yielding a final value at most as small. Therefore that singleton is harmful. Contrapositive: a set of individually harmless old-distance clamps cannot jointly harm the final vector for pure increases under this recurrence.

Assumptions: exact scalar arithmetic, monotone weight increase on a fixed graph, synchronous min-plus updates with self-carry, fixed horizon, and final distance-vector equality. The clean solve must already be correct when interpreting harm relative to Dijkstra. This is not a theorem for predecessor tie choices, bottleneck witnesses, nonmonotone edits, learned MLP states or altered schedules. Zero observed increase failures are expected from this structure; they should not be sold as an unexplained empirical discovery.

## 7. Computation and evidential limits

The extension finished in **20.98 seconds** on this host for its executed configuration; this is experiment runtime, not a solver speed benchmark. Exact-mask enumeration, singleton labeling and oracle calls are diagnostic costs. They would overwhelm many small graph solves if used online.

Matched mask size equals matched skipped scalar destination updates. It does **not** equal matched incoming-edge work: the graph has outdegree four, but varying indegree. Per-policy skipped incoming-edge counts are stored in each case. There is no wall-clock correctness–computation frontier established here. Compare incoming-edge budgets and selection overhead before asserting one.

The run reuses the supplied paired seeds, so it is an independent implementation and new analysis, **not a new independent dataset**. Numerical changes are rare, oracle-filtered eligibility changes with k/sign, many all-slot candidates are unchanged, and retained unchanged slots can even repair a mixed trajectory. The four-slot oracle's superiority over one singleton tie order cannot establish a general learned-policy advantage. No neural correctness or representation-learning result follows from these scalar experiments.

## 8. Reproduce

From the repository root:

```bash
python3 -B Findings/Reuse_Experiment_Kit/trace_audit.py > research/interaction_retention/results/audit.reproduced.json
python3 -B Findings/Reuse_Experiment_Kit/paired.py > research/interaction_retention/results/paired.reproduced.json
python3 -B research/interaction_retention/symbolic_validation.py
python3 -B research/interaction_retention/audit_saved_case.py
```

The extension defaults are 500 graphs per size, 12 rounds, candidate cap 12. Its JSON includes each graph ID, sign, edit, candidate pool, selected masks, failures, exact random expectations and operation counts. [Detailed results](/mnt/shared/Code/AI_Memory_Retention/research/interaction_retention/results/symbolic_extension.json) · [Compact summary](/mnt/shared/Code/AI_Memory_Retention/research/interaction_retention/results/symbolic_summary.json).
