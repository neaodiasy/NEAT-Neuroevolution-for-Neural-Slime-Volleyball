# Report Checklist

Use this as a final sanity check before submitting the Google Doc.

## Required By Prompt

- [ ] Explain the original NEAT idea from Stanley and Miikkulainen (2002).
- [ ] State that SlimeVolley controller is strictly feed-forward.
- [ ] State that no recurrent connections are used.
- [ ] State that no GA weights, GA conversion, or demonstrations are used.
- [ ] Explain environment inspection: observation shape, action space, controlled side, reward sign.
- [ ] Explain observation/action design: augmented observation and legal action table.
- [ ] Document training process, not only final result.
- [ ] Include final network visualization.
- [ ] Include SlimeVolley GIF.
- [ ] Discuss complexification.
- [ ] Discuss activation functions in the final network.
- [ ] Include final evaluation metrics.
- [ ] Include ablations / failures / rejected refinements.
- [ ] Include Backprop NEAT/JAX toy classification if this is part of the same Task 1.
- [ ] Include references.

## Final SlimeVolley Numbers

Final policy:

`stage2_attack_lossctrl_v6_screen_g40`

Full internal-AI audit:

| Seeds | Mean score | Win rate | Draw/win rate | Lose rate |
|---|---:|---:|---:|---:|
| `0-999` | `+0.202` | `23.4%` | `92.4%` | `7.6%` |
| `1000-1999` | `+0.206` | `24.0%` | `91.5%` | `8.5%` |
| Combined `0-1999` | `+0.204` | `23.7%` | `91.95%` | `8.05%` |

Final network:

- Nodes: `44`
- Enabled connections: `43`
- Total connections: `240`
- Activations: `gauss:5`, `identity:7`, `relu:4`, `sigmoid:10`, `sin:11`, `tanh:7`

## Final Backprop NEAT/JAX Numbers

| Task | Validation accuracy | Hidden nodes | Enabled connections |
|---|---:|---:|---:|
| Circle | `0.981` | `3` | `8` |
| XOR | `1.000` | `3` | `7` |
| Spiral | `0.984` | `2` | `9` |

## Figures To Insert

SlimeVolley:

- `01_slimevolley_final/figures/stage2_attack_lossctrl_v6_screen_g40_network.png`
- `01_slimevolley_final/figures/stage2_attack_lossctrl_v6_screen_g40_activation_counts.png`
- `01_slimevolley_final/figures/complexification.png`
- `01_slimevolley_final/figures/fitness_score.png`
- `01_slimevolley_final/gif/current_best_seed1324_win_score4.gif`

Backprop NEAT:

- `03_backprop_neat_jax/circle/circle_decision_boundary.png`
- `03_backprop_neat_jax/circle/circle_network.png`
- `03_backprop_neat_jax/xor/xor_decision_boundary.png`
- `03_backprop_neat_jax/xor/xor_network.png`
- `03_backprop_neat_jax/spiral_refined/spiral_decision_boundary.png`
- `03_backprop_neat_jax/spiral_refined/spiral_network.png`

## References To Cite

- Stanley and Miikkulainen, 2002, *Evolving Neural Networks Through Augmenting Topologies*.
- SlimeVolleyGym / Neural Slime Volleyball.
- Ha, 2016, *Backprop NEAT: The Grandfather of Neural Architecture Search*.
- `hardmaru/backprop-neat-js` for Circle/XOR/Spiral toy tasks.
- Weight Agnostic Neural Networks as related NEAT-like architecture-search motivation.
- `neat-python` as the implementation base used for SlimeVolley NEAT.
