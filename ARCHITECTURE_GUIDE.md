# LAMP architecture guide

Investigation date: 14 December 2026 (Asia/Dhaka). Source: the [official repository at commit 69f6eb5](https://github.com/FabriDeCastelli/LAMP/tree/69f6eb53316ef19296fce4fd25e0a57cb128c231), full SHA `69f6eb53316ef19296fce4fd25e0a57cb128c231`. The checkout is unmodified. The [paper](https://proceedings.mlr.press/v306/de-castelli26a.html) is *Adaptive Memory Retention in Dynamic Graphs*, De Castelli et al., ICML 2026, PMLR 306, pp. 23292–23315.

## What the model actually remembers

LAMP keeps one vector of numbers per node. For example, ChickenPox has 20 nodes (counties), each with a 32-number hidden state in the selected configuration. A new graph snapshot supplies observations; the model combines these with the previous hidden state, exchanges information between neighboring nodes, and predicts a value at each node. The hidden state is learned numerical information, not a database of past observations, a saved reasoning trace, or a transformer KV cache.

**“Adaptive” means learned during training.** The released dissipation module contains one trainable scalar per hidden channel, shared by every node, graph, snapshot, and Euler step. Its forward method takes no input. It does not produce a different gate for each problem or detect which prior facts became invalid. Its effect on the dynamics still depends on the current state through multiplication and the nonlinear activation.

Evidence labels in these guides: **source-verified** means inspected in the pinned source; **executed** means supported by saved outputs; **proposed** means not implemented or measured here. The equations below are source-verified, with a small numerical equivalence check executed by the smoke test. Benchmark-level claims remain the authors’ results.

## Source map

| Responsibility | File and symbols |
|---|---|
| Model, zero initialization, state return | [src/models/lamp.py][lamp]: `LAMP.__init__`, `forward`, `reset_state` |
| Impulse and graph dynamics | [src/layers/convolutions/lamp_conv.py][conv]: `LAMPConv.impulse_map`, `continuous_flow`, `normalized_adjacency` |
| Learned damping | [src/layers/attention/dissipative.py][damping]: `AdaptiveDissipativity` |
| Channel mixing | [src/layers/parameterizations/dissipative_antisymmetric.py][mix]: `DissipativeAntiSymmetric.forward` |
| Neighbor aggregation | [src/layers/convolutions/simple_conv.py][message]: `ConstrainedMessagePassing.forward`, `message` |
| Matrix constraints | [antisymmetric.py][anti]: `AntiSymmetric`; [symmetric.py][sym]: `Symmetric` |
| Numerical integration | [src/layers/discretizations/euler.py][euler]: `ForwardEuler.forward` |
| Predictions | [src/layers/readout.py][readout]: `NodePredictor`, `LinkPredictor`, `get_predictor` |
| Learning and evaluation | [src/training.py][training]: `predict_snapshots`, `predict_sequences`, `train_epoch`, `evaluate`, `fit` |
| Graph sequence storage | [src/datasets/dynamic_data.py][dynamic]: `DynamicData.__getitem__` |

## Read the equations from input to output

Let `N` be the number of nodes, `F` the input features per node, `d` the hidden dimension, `E` the number of directed edge entries, and `T` the number of snapshots. Each snapshot is a PyTorch Geometric `Data` object:

- `x`: floating-point tensor `[N, F]`.
- `edge_index`: integer tensor `[2, E]`; each column is `(source, target)`.
- `edge_attr`: optional scalar weight per edge; the current core does not implement arbitrary vector edge features.
- `y`: supervised targets, used by the trainer rather than by the model forward pass.
- `link_pred_ids`: queried source/target pairs for link prediction; `mask` selects the root prediction for leaf counting.

The model API is `prediction, new_h = model(snapshot, prev_h)`. When `prev_h` is `None`, `LAMP.forward` creates zeros of shape `[N, d]`. The caller must preserve node identity and row order across snapshots. There is no automatic alignment for node insertion, deletion, or reordering.

### 1. Inject the current observation

With learned matrix `U` of shape `[F, d]`:

\[
H_t^{(0)} = (H_{t-1} + \mu X_t U)/\xi.
\]

This is `LAMPConv.impulse_map`, corresponding to paper Eq. 5. `mu` and `xi` are configured scalars, not learned parameters. With `xi=1`, old and new information are added. With `xi=2`, both are divided by two: the old state already decays at every snapshot independently of Gamma. “No dissipation” in an ablation therefore does not necessarily mean no forgetting anywhere.

### 2. Construct the damping and channel transforms

The code calls its raw trainable vector `diagonal`; here we denote it by `a` to distinguish it from the configuration field `gamma`:

\[
a_j=\log\frac{\gamma_0}{1-\gamma_0},\quad g_j=\operatorname{sigmoid}(a_j),
\qquad \Gamma=\operatorname{diag}(g),\qquad M=W-W^\top-\Gamma.
\]

The sigmoid restricts learned coefficients to `(0,1)`. The configuration `gamma=0.01` initializes the *effective coefficient* to 0.01; it does not initialize the raw vector to 0.01. The raw value is approximately −4.595. Learned initialization requires `0 < gamma < 1`; use `dissipation="fixed", gamma=0.0` for an actual zero-damping model.

`S.linear.weight` is **skew-symmetric**, constructed from its upper triangle minus its transpose. `K.linear.weight` is **symmetric**, upper triangle plus its transpose (including twice the stored diagonal). This naming is easy to misread: S and K describe the graph-side symmetry, not the symmetry of their feature-weight matrices. The combination of symmetric graph mixing with skew feature mixing, and vice versa, gives a skew operator on the flattened node-channel state.

### 3. Normalize edges and exchange messages

`normalized_adjacency` removes self loops, converts the edge list to an undirected graph, and computes weighted degrees. This also discards original directionality for directed input graphs. PyG coalesces duplicate weighted edges during this conversion; do not silently preprocess the input a second time. With source `u`, target `v`, edge weight `w_uv`, and weighted degree `q_u`, the returned edge weights are:

\[
s_{uv}=-w_{uv}/\sqrt{q_uq_v},\qquad
k_{uv}=-w_{uv}/q_u+w_{uv}/q_v.
\]

For each target node v, `ConstrainedMessagePassing` sums transformed source states:

\[
S_v=\sum_{u\to v}s_{uv}(H_uV^\top),\qquad
K_v=\beta\sum_{u\to v}k_{uv}(H_uZ^\top),
\]

where `V=S.linear.weight` and `Z=K.linear.weight`. This source-to-target expression is the safest way to reconcile implementation signs with the paper’s matrix conventions. For a dense implementation, use `B[target, source]`, not `B[source, target]`; the distinction changes the sign of the antisymmetric adjacency term. The smoke test independently constructs these dense matrices and matches the upstream result.

On an unweighted regular graph all connected nodes have equal degree, making K zero. A four-node path with degrees 1,2,2,1 is therefore more informative than a simple cycle for testing this component. Degree normalization also assumes usable nonnegative graph weights; signed trust labels should not be mistaken for automatically supported signed adjacency weights.

### 4. Take L numerical evolution steps

For `l = 0, …, L−1`:

\[
Q^{(l)}=H^{(l)}M^\top+S(H^{(l)})+K(H^{(l)})+b,
\qquad
H^{(l+1)}=H^{(l)}+\epsilon\tanh(Q^{(l)}).
\]

This is a forward-Euler update: evaluate a proposed rate of change, multiply by a small step size, and add it to the state. `activation` is configurable, with `tanh` used in the inspected paper configurations. The same parameters are reused across the L steps and across snapshots. Graph normalization and M are computed once per snapshot call; neighbor messages are recomputed each inner step. There is no adaptive ODE solver, `torchdiffeq`, adjoint method, learned stopping rule, or computation-skipping mechanism here. “Adaptive memory” does not mean adaptive computational cost.

The damping enters *inside* the nonlinear vector field. It is not a direct update `H *= sigmoid(gate)` and is not generally equivalent to exponential decay. In the isolated scalar, linear, no-input system, `dh/dt = −g h` gives `h(t)=exp(−g t)h(0)`; that is an intuition, not the full LAMP trajectory.

### 5. Decode the prediction and carry the state

For a node task, `NodePredictor` applies `Linear(d,d//2) → LeakyReLU → Linear(d//2,output_dim)` to each node independently. The tiny `d<2` case uses one linear layer. For links, `LinkPredictor` concatenates the source and target states and uses a `2d → d → output_dim` MLP. Link outputs are logits; binary cross-entropy with logits trains them, and sigmoid is applied for F1/AUC scoring. There is no separate graph-pooling readout implemented, despite broad wording in the model docstring: non-`link` levels use the node head.

The result is `(y_t, H_t^{(L)})`. Predictions do not feed back as next-step observations. `LAMP.reset_state()` is a no-op because state lives in the caller, not a persistent model buffer.

```mermaid
flowchart LR
    X[Snapshot features X_t] --> U[Linear input projection U]
    OLD[Previous node states] --> J[Impulse: add and divide by xi]
    U --> J
    E[Snapshot edges] --> A[Normalized graph couplings]
    J --> FLOW[L Euler steps: mixing, messages, damping, tanh]
    A --> FLOW
    G[Learned channel coefficients Gamma] --> FLOW
    FLOW --> H[Updated hidden states]
    H --> NEXT[Next snapshot]
    H --> HEAD[Node or link MLP]
    HEAD --> Y[Prediction]
```

## How retention is trained

`training.fit` creates Adam over **all model parameters**, including the input projection, channel matrices, biases, readout, and dissipation logits. Prediction error is the supervision. There are no target memory labels, explicit retention rewards, auxiliary memory loss, or separate pretraining of Gamma. PyTorch records the unrolled operations; `loss.backward()` differentiates through them; `optimizer.step()` updates the parameters. For a sigmoid coefficient, `dg_j/da_j = g_j(1−g_j)`, so very small or large coefficients can have weak gradients.

State lifetime is part of the experimental method:

- **Node/link training:** contiguous, unshuffled batches of snapshots. `predict_snapshots` starts `h=None` for every batch. Backpropagation spans that batch, then state is discarded rather than carried with `.detach()`. ChickenPox uses 16 snapshots per training batch.
- **Node/link validation and testing:** each split starts from zero and is processed as a complete chronological sequence, without carrying a state from training into validation or validation into testing. This differs from the training reset interval.
- **Leaf counting:** independently sampled sequences are batched as disconnected graphs at each timestep. State is carried through the entire T-step sequence, and only the root output at the final timestep is supervised. Intermediate readouts are computed but not used in the loss. No hidden-state detach truncates this sequence in the LAMP path.

Adam’s configured `weight_decay=1e-4` also acts on the raw dissipation logits. For a negative logit, ordinary L2 regularization pulls it toward zero, which moves sigmoid toward 0.5 and increases damping. **An observed change in Gamma is not by itself proof of task-specific forgetting.** In our first ChickenPox batch, the task-gradient L2 norm on these logits was `3.07615e-5`, versus `2.59939e-3` for the weight-decay contribution (about 84.5×). This is a measured initial-batch diagnostic, not a conclusion about every later step or every benchmark. The synthetic smoke test separately verifies a nonzero task gradient and a parameter update using Adam without weight decay.

## Stability: intuition and limits

For the linear continuous system `dh/dt = Ah`, a skew-symmetric A gives `d||h||²/dt=0`. Subtracting a positive diagonal can damp this motion. This explains the design choice, but does not establish unconditional norm preservation or contraction for the nonlinear, driven, discretized model.

The paper’s Theorem 2.1 explicitly balances a state-dependent coupling expansion term against damping. Its bounded-state condition also involves `xi`; not every configuration satisfies that sufficient condition automatically. Euler stability additionally requires `|1+epsilon*lambda| <= 1` for each linearized mode. Pure imaginary nonzero eigenvalues yield `sqrt(1+(epsilon*omega)^2)>1` under Euler. Positive damping helps but arbitrary step sizes and weights are not guaranteed stable. The implementation does not check these inequalities, adapt epsilon, or enforce a spectral-norm bound. Avoid treating the source docstring’s “stable, non-expansive Jacobian” wording as a blanket numerical guarantee.

## What is graph-specific, and what is separable?

`AdaptiveDissipativity`, `DissipativeAntiSymmetric`, `ForwardEuler`, and the impulse equation use ordinary PyTorch tensors and can be studied independently. Their transferable idea is a conservative recurrent dynamics plus learned channel damping. `ConstrainedMessagePassing`, adjacency normalization, snapshot batching, node identity, and task loaders are graph-specific. The damping component is small and separable as code; the effectiveness of transplanting it into a different architecture is **untested** and depends on that architecture’s dynamics. A checkpoint’s channels cannot simply be assigned semantic meanings such as “fact valid” or “subproblem solved.”

## Costs and the separate traffic model

Core compute is approximately `O(T L (N d² + E d) + T N F d)` plus readout. Inference can carry one `[N,d]` state; training through a full sequence retains intermediate autograd tensors and has memory growth with T and L. Zeroing damping does not skip any graph operations or reduce state allocation. Parameter storage includes full matrices even when parametrizations use only upper triangles; our `d=32,F=4` model has 3,809 stored parameter elements, not 3,809 independent constrained degrees of freedom.

`traffic_forecasting/lamp_tsl.py` is a separate `tsl` model: it initializes state from an encoder and node embedding (or zeros), consumes a 12-step input window, then evolves with zero input over a 12-step horizon. It applies dropout and its own readout. The LA/Bay configs use hidden size 512, Adam, masked MAE, early stopping/checkpointing on validation MAE, and 70/10/20 temporal splits. Metrics include MAE, RMSE, MAPE and 60-minute horizon values. This pipeline was inspected, not installed or run.

Source caveat: its constructor accepts `dissipation` and `antisymmetric_weights`, but `_make_conv` does not forward these options to `LAMPConv`. Thus changing those traffic configuration fields would not perform the intended ablation in this commit. Some other compatibility flags are also stored without affecting the core. Use the main node/link/CLC implementation for the documented dissipation ablations; any future traffic fix must be a separate, tested patch.

[lamp]: https://github.com/FabriDeCastelli/LAMP/blob/69f6eb53316ef19296fce4fd25e0a57cb128c231/src/models/lamp.py
[conv]: https://github.com/FabriDeCastelli/LAMP/blob/69f6eb53316ef19296fce4fd25e0a57cb128c231/src/layers/convolutions/lamp_conv.py
[damping]: https://github.com/FabriDeCastelli/LAMP/blob/69f6eb53316ef19296fce4fd25e0a57cb128c231/src/layers/attention/dissipative.py
[mix]: https://github.com/FabriDeCastelli/LAMP/blob/69f6eb53316ef19296fce4fd25e0a57cb128c231/src/layers/parameterizations/dissipative_antisymmetric.py
[message]: https://github.com/FabriDeCastelli/LAMP/blob/69f6eb53316ef19296fce4fd25e0a57cb128c231/src/layers/convolutions/simple_conv.py
[anti]: https://github.com/FabriDeCastelli/LAMP/blob/69f6eb53316ef19296fce4fd25e0a57cb128c231/src/layers/parameterizations/antisymmetric.py
[sym]: https://github.com/FabriDeCastelli/LAMP/blob/69f6eb53316ef19296fce4fd25e0a57cb128c231/src/layers/parameterizations/symmetric.py
[euler]: https://github.com/FabriDeCastelli/LAMP/blob/69f6eb53316ef19296fce4fd25e0a57cb128c231/src/layers/discretizations/euler.py
[readout]: https://github.com/FabriDeCastelli/LAMP/blob/69f6eb53316ef19296fce4fd25e0a57cb128c231/src/layers/readout.py
[training]: https://github.com/FabriDeCastelli/LAMP/blob/69f6eb53316ef19296fce4fd25e0a57cb128c231/src/training.py
[dynamic]: https://github.com/FabriDeCastelli/LAMP/blob/69f6eb53316ef19296fce4fd25e0a57cb128c231/src/datasets/dynamic_data.py
