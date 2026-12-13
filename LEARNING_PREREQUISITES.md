# Learning prerequisites for undergraduate LAMP researchers

This reading path assumes basic programming but no prior PyTorch, GNN, or differential-equation experience. Work through the ideas in order, then use the [architecture guide](/mnt/shared/Code/AI_Memory_Retention/ARCHITECTURE_GUIDE.md) as a source-code companion. Suggested exercises below are learning activities, not reported experimental results.

## 1. Arrays, vectors and matrix multiplication

A tensor is a multidimensional array. A node feature vector is a list of measurements. Stacking one row per node produces a matrix. In the small ChickenPox run, `X` has shape `[20,4]` and contains four past observations for each county. `U` has shape `[4,32]`; `X @ U` therefore has shape `[20,32]`. The 32 columns are learned latent channels rather than named physical measurements.

Learn shapes, indexing, transpose, matrix multiplication, elementwise operations, sums, and broadcasting. Understand that `H @ W.T` mixes channels within a node, while a graph adjacency matrix multiplied on the left mixes nodes. These are different axes of communication.

**Readiness exercise:** explain every dimension in `(H + X @ U) / 2`, and calculate a two-node, two-feature example by hand. Check that permuting nodes requires permuting graph indices and state rows consistently.

## 2. Supervised learning and honest evaluation

A neural network maps inputs to predictions using adjustable numbers called parameters. A loss measures disagreement with target answers. For regression, mean squared error is `mean((prediction-target)**2)` and mean absolute error is `mean(abs(prediction-target))`. MSE penalizes larger mistakes more strongly. Their units depend on preprocessing: our ChickenPox metrics use supplied transformed values, not raw case counts.

Training data updates parameters; validation data chooses settings and stopping points; test data estimates performance after those choices. A random seed controls pseudorandom initialization and sampling. One lucky seed is not an aggregate result. A reported mean and standard deviation should specify how many independent runs were used. For time series, chronological splitting prevents future targets from being used as training examples, but preprocessing must also be audited.

**Readiness exercise:** explain why choosing the best epoch from test MSE contaminates evaluation, and why one three-epoch run near a paper's ten-run mean does not reproduce that paper result.

## 3. Gradients and PyTorch

A derivative says how a small change affects a quantity. A gradient collects derivatives with respect to many parameters. The chain rule lets us differentiate a long sequence of operations. PyTorch autograd records these operations so `loss.backward()` can compute gradients. An optimizer uses them to update parameters; Adam also maintains running statistics of gradients.

Read the [official PyTorch autograd tutorial](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html). For this repository, learn `Tensor`, `nn.Module`, `nn.Parameter`, `forward`, `requires_grad`, `zero_grad`, `backward`, `step`, `train`, `eval`, `no_grad`, `state_dict` and `load_state_dict`. The linked tutorial tracks current PyTorch; run this project with its pinned version rather than upgrading to match the tutorial.

`model.eval()` changes behavior of layers such as dropout; it does not by itself disable gradient recording. `torch.no_grad()` avoids recording gradients during evaluation. `.detach()` cuts gradient history. `None` as an initial hidden state tells LAMP to start from zeros; it is not the same operation as detaching an existing state.

**Readiness exercise:** predict the sign of the derivative of `(w*x-y)**2` with respect to w. Then inspect the smoke-test assertion that the final loss has a nonzero gradient with respect to the first snapshot's features.

## 4. Recurrent states and backpropagation through time

A recurrent model uses `h_t = f(x_t, h_(t-1))`. The hidden state summarizes past inputs so the entire raw history need not be supplied again during inference. Reusing the same function at each timestep means parameters are shared, not that hidden values stay constant.

Training differentiates through the unrolled sequence. Long chains can shrink or amplify gradients. This makes distant inputs difficult to learn from and creates numerical problems. LAMP's conservative mixing is motivated partly by preserving useful information across these chains.

Study `predict_snapshots` and `predict_sequences` in the [original trainer](https://github.com/FabriDeCastelli/LAMP/blob/69f6eb53316ef19296fce4fd25e0a57cb128c231/src/training.py). In this implementation, snapshot training resets state per batch, while leaf-counting training carries state across a complete sequence. Training-memory cost grows because autograd needs intermediate values; a compact inference state does not imply constant-memory training.

**Readiness exercise:** draw three timesteps and trace how a final prediction can depend on the first input. Explain what resetting between timestep 1 and 2 would remove.

## 5. Graphs and message passing

A graph represents entities as nodes and relationships as edges. In ChickenPox, nodes are counties and edges indicate neighborhoods. A GNN lets each node aggregate information from neighbors. In PyG's default convention, `edge_index[0]` identifies sources and `edge_index[1]` identifies targets. A sum aggregator adds messages from all incoming sources. A node with no useful neighbors still has its own channel-mixing dynamics in LAMP.

Read the [official PyG message-passing tutorial](https://pytorch-geometric.readthedocs.io/en/latest/tutorial/create_gnn.html), then inspect `ConstrainedMessagePassing`. Its message is an edge weight times a transformed source state. Normalizing by degrees adjusts for different numbers or weights of connections. A batch of independent graphs can be represented as a disconnected larger graph, provided indices and masks are shifted correctly.

**Readiness exercise:** on the four-node path 0–1–2–3, calculate degrees and identify where antisymmetric normalized edge weights are nonzero. Explain why regular graphs are poor tests of LAMP's K contribution.

## 6. Differential equations and forward Euler

An ordinary differential equation gives the instantaneous rate of change of a state: `dh/dt=f(h)`. A numerical integrator approximates that continuous evolution with discrete steps. Forward Euler uses `h_next = h + epsilon*f(h)`.

LAMP uses a neural network to define f. Each incoming snapshot creates a discrete jump (the impulse map), followed by L Euler steps of latent evolution. There are two clocks: the sequence of observed snapshots and the inner numerical steps. L is not the number of past snapshots. The approximate integration interval is `epsilon*L`.

Read the [Neural Ordinary Differential Equations paper](https://arxiv.org/abs/1806.07366) for background, then LAMP's Eqs. 1–8. General neural ODE methods can use sophisticated solvers and adjoint gradients. This implementation uses a fixed Python loop and ordinary backpropagation through Euler steps; do not attribute solver adaptation or constant-memory adjoint training to it.

**Readiness exercise:** for `dh/dt=-0.1*h`, starting at h=1 with epsilon=0.1, compute one Euler step: 0.99. Compare repeated steps with the continuous solution `exp(-0.1*t)`. Then explain why the full graph model is more complicated than scalar decay.

## 7. Skew symmetry, dissipation and numerical stability

A matrix is skew-symmetric if `A.T=-A`; in a linear continuous system it rotates/mixes without changing squared Euclidean norm. A symmetric matrix satisfies `A.T=A`. A positive diagonal subtracted from a linear operator supplies damping. LAMP combines these ideas across nodes and channels.

The sigmoid maps a number to `(0,1)`. Its inverse is `log(g/(1-g))`. LAMP learns this raw logit and turns it into a channel damping coefficient. The gradient multiplier `g*(1-g)` becomes small near the endpoints. Regularization on the logit has a different meaning from regularization directly on the effective damping.

Stable continuous equations can still be approximated unstably by a poor numerical step. For an eigenvalue lambda, Euler's linearized multiplier is `1+epsilon*lambda`. Inspect its magnitude before assuming it cannot expand. The nonlinear graph model and input impulses add further conditions. An eigenvalue discussion is not proof that every run has bounded states or preserves every relevant fact.

**Readiness exercise:** show that a nonzero purely imaginary lambda gives a multiplier with magnitude greater than one under Euler. Explain why setting Gamma=0 is both a memory ablation and a numerical-stability change.

## 8. Reproduction before extension

Read code and configuration together. Learn to pin Git commits, isolate environments, record dataset checksums, distinguish parameter values from hyperparameters, time complete processes versus training loops, and report peak RAM separately from GPU memory. Preserve errors rather than replacing them with invented results. Use a clean output directory for a new experiment.

Suggested practical order:

1. Read the input/output walkthrough and identify `U`, `W`, Gamma, S, K and the readout in the source.
2. Run the supplied smoke test and explain every assertion.
3. Inspect the recorded three-epoch settings and checkpoint scores; do not launch full grids accidentally.
4. Plan a complete small dataset assessment with a fixed resource budget.
5. Compare adaptive, fixed and zero damping using the exact protocol, then design a separately labeled controlled ablation if needed.
6. Only after these checks, consider edited-input experiments and exact prefix-state reuse.

**Final readiness questions:** What information is retained, where is it stored, and who resets it? Which numbers are optimized? What is the training target? Which measurements demonstrate correctness versus merely execution? What would count as evidence of saved computation after an input modification? Being able to answer these is more useful than memorizing architecture names.
