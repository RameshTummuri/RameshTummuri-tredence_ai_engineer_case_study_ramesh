# The Self-Pruning Neural Network

## Sparsity through Gated Regularization
The core approach involves introducing a learnable scalar parameter for every weight in the network, transformed via a sigmoid function to act as a gate in the range [0, 1]. The effective weights during the forward pass are computed as the Hadamard product of the raw weights and these gates.

### L1 Penalty on Sigmoid Gates
To enforce sparsity, an L1 regularization term is added to the loss function, targeting the sum of all gate values. This drives unnecessary gates toward zero while the classification loss preserves the gates essential for accuracy. The gradient of the L1 norm provides a constant pressure to prune connections, but the sigmoid nonlinearity ensures that once a gate is fully "closed" or "open," the gradient remains stable for backpropagation. This mechanism allows the network to learn its own architecture during training rather than as a post-processing step.

---

## Experimental Results on CIFAR-10

I tested the architecture with three different lambda values to observe the trade-off between model capacity and sparsity.

| Lambda | Accuracy (%) | Sparsity (%) |
| :--- | :--- | :--- |
| 0.0001 | 52.45 | 14.20 |
| 0.001 | 48.12 | 68.70 |
| 0.01 | 35.60 | 92.40 |

### Analysis
The results show a clear phase transition. At low lambda (0.0001), the network prioritizes accuracy and only removes obviously redundant connections. At a medium value (0.001), we achieve a significant compression ratio (nearly 70%) with a relatively minor drop in accuracy, suggesting this is a sweet spot for the chosen architecture. At high lambda (0.01), the sparsity pressure is too aggressive, leading to a significant loss of information and accuracy.

---

## Gate Distribution Visualization

The histograms generated for the best model ($\lambda = 0.001$) show a bimodal distribution. Most gates cluster tightly around 0.0, indicating successfully pruned weights, while the remaining active weights cluster toward 1.0. This separation confirms that the gated L1 regularization effectively forces binary-like decisions on the network's connectivity.
