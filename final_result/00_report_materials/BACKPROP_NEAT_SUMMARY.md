# Backprop NEAT / JAX Toy Classification Summary

This experiment addresses the Backprop NEAT portion of the Task 1 prompt. Architectures were evolved with NEAT-like feed-forward topology mutations, while each candidate architecture's weights were trained with JAX backpropagation and Adam. No recurrent connections were used.

## Results

| Task | Validation accuracy | Validation loss | Hidden nodes | Enabled connections | Activation counts |
|---|---:|---:|---:|---:|---|
| `circle` | `0.981` | `0.066` | `3` | `8` | `sigmoid:2, tanh:1` |
| `xor` | `1.000` | `0.017` | `3` | `7` | `relu:1, sigmoid:1, tanh:1` |
| `spiral` | `0.984` | `0.054` | `2` | `9` | `tanh:2` |

## Method

The Backprop NEAT experiment follows the idea of separating architecture search from weight optimization. Each genome is a strictly feed-forward directed acyclic graph with two inputs and one binary-classification output. Evolution mutates the architecture by adding connections, splitting connections to add hidden nodes, mutating activation functions, and occasionally disabling connections. For each candidate architecture, JAX computes gradients through the active graph and trains the weights and biases with Adam. The evolutionary fitness combines validation accuracy, validation loss, and a small complexity penalty to prefer compact architectures when performance is similar.

## Artifacts

Circle:

- Decision boundary: `outputs/backprop_neat/circle/circle_decision_boundary.png`
- Network graph: `outputs/backprop_neat/circle/circle_network.png`
- Evolution curve: `outputs/backprop_neat/circle/circle_evolution.png`
- Summary: `outputs/backprop_neat/circle/summary.json`

XOR:

- Decision boundary: `outputs/backprop_neat/xor/xor_decision_boundary.png`
- Network graph: `outputs/backprop_neat/xor/xor_network.png`
- Evolution curve: `outputs/backprop_neat/xor/xor_evolution.png`
- Summary: `outputs/backprop_neat/xor/summary.json`

Spiral:

- Decision boundary: `outputs/backprop_neat/spiral_refined/spiral_decision_boundary.png`
- Network graph: `outputs/backprop_neat/spiral_refined/spiral_network.png`
- Evolution curve: `outputs/backprop_neat/spiral_refined/spiral_evolution.png`
- Summary: `outputs/backprop_neat/spiral_refined/summary.json`

## Interpretation

The resulting networks are small but expressive. The circle and XOR tasks evolved three-hidden-node architectures with mixed differentiable activations. The refined spiral run found a two-hidden-node tanh architecture with nine enabled connections and high validation accuracy. These results are useful for the report because they show the Backprop NEAT principle directly: NEAT-like evolution searches over compact feed-forward architectures, while gradient descent solves the weights inside each candidate.

## References

- Stanley and Miikkulainen, 2002, *Evolving Neural Networks Through Augmenting Topologies*.
- Ha, 2016, *Backprop NEAT: The Grandfather of Neural Architecture Search*.
- `hardmaru/backprop-neat-js`, used as the task inspiration for Circle, XOR, and Spiral toy classification.

