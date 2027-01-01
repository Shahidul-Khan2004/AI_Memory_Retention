## Cross-entropy loss

### Training

- **Round 1**
  - Stopped at 22 epoch
  - 98% accuracy
- **Round 2**
  - Stopped at 61 epoch (after achieving 100% accuracy)

### Inference

- **Round 1**
  - 487 incorrect out of 50k
- **Round 2**
  - 6 incorrect out of 50k

## Squared margin loss with regularization

$$
L = \sum_i \max(0, 1 - m_i)^2 + 0.01 \lVert \theta - \theta_{\text{original}} \rVert^2
$$

### Training

- **Round 1**
  - Only train the digit head on ~93k problems

### Inference

- **Round 1**
  - 100% accuracy on 50k random problems
  - 81.81% accuracy on length generalization (16, 32, 64, 128)