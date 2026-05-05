# Report Writing Pack: Part 1 NEAT Slime Volleyball

This file is a compact guide for writing the final Google Doc report. It now covers both Task 1 components shown in the screenshots:

1. NEAT for Neural Slime Volleyball.
2. Backprop NEAT / JAX for 2D toy classification tasks.

## What The Prompt Requires

Checklist from the prompt screenshots:

- Explain that the method is NEAT: evolving topology and weights together.
- Reference and discuss the original NEAT paper.
- Use strictly feed-forward networks; no recurrent connections.
- Train/evolve a NEAT agent to play against the internal Neural Slime Volleyball AI.
- Document what was done, not only final score.
- Include network visualizations.
- Include GIF animation of the NEAT agent against the internal AI.
- Comment on complexification.
- Comment on activation functions and interesting structures.
- Discuss whether direct training or self-play was used.
- Be honest about failed attempts and ablations.

Important scope note:

- The screenshots also show AI Scientist material. That appears to be a later/open-ended part, not the SlimeVolley/Backprop NEAT section. Do not mix AI Scientist claims into this Task 1 report unless you are submitting a separate part.

## Final Result To Report

Final selected champion:

`stage2_attack_lossctrl_v6_screen_g40`

Stable genome:

`outputs/champions/current_best_genome.pkl`

Training method:

From-scratch, strictly feed-forward, multi-activation, free-topology NEAT. No GA weights, no GA conversion, no teacher-action imitation, no GA demonstrations.

Primary full internal-AI audit:

| Seeds | Mean score | Win rate | Draw/win rate | Lose rate | Min | Max |
|---|---:|---:|---:|---:|---:|---:|
| `0-999` | `+0.202` | `23.4%` | `92.4%` | `7.6%` | `-2` | `+3` |
| `1000-1999` | `+0.206` | `24.0%` | `91.5%` | `8.5%` | `-2` | `+4` |
| Combined `0-1999` | `+0.204` | `23.7%` | `91.95%` | `8.05%` | - | - |

This passes the target criterion `mean_score > 0` against the full internal AI.

## Backprop NEAT / JAX Results

Implementation:

- Script: `scripts/train_backprop_neat_jax.py`
- Core module: `src/backprop_neat_jax.py`
- Output directory: `outputs/backprop_neat/`
- Summary: `outputs/report/BACKPROP_NEAT_SUMMARY.md`

Method:

Architectures are evolved with NEAT-like feed-forward topology mutations. For each architecture, weights and biases are trained with JAX backpropagation and Adam. A small complexity penalty encourages compact architectures.

Toy task results:

| Task | Validation accuracy | Validation loss | Hidden nodes | Enabled connections |
|---|---:|---:|---:|---:|
| Circle | `0.981` | `0.066` | `3` | `8` |
| XOR | `1.000` | `0.017` | `3` | `7` |
| Spiral | `0.984` | `0.054` | `2` | `9` |

Backprop NEAT artifacts:

- Circle decision boundary: `outputs/backprop_neat/circle/circle_decision_boundary.png`
- Circle network: `outputs/backprop_neat/circle/circle_network.png`
- XOR decision boundary: `outputs/backprop_neat/xor/xor_decision_boundary.png`
- XOR network: `outputs/backprop_neat/xor/xor_network.png`
- Spiral decision boundary: `outputs/backprop_neat/spiral_refined/spiral_decision_boundary.png`
- Spiral network: `outputs/backprop_neat/spiral_refined/spiral_network.png`
- Final CSV: `outputs/backprop_neat/final_summary.csv`

## Final Network

Topology:

- Nodes: `44`
- Enabled connections: `43`
- Total historical connections: `240`

Activation counts:

- `gauss`: `5`
- `identity`: `7`
- `relu`: `4`
- `sigmoid`: `10`
- `sin`: `11`
- `tanh`: `7`

Suggested interpretation:

The final network is not a tiny fixed MLP. It complexified into a larger heterogeneous topology with a diverse set of activation functions. The relatively high use of `sin`, `sigmoid`, and `identity` suggests that evolution preserved a mixture of nonlinear gating, oscillatory transformations, and near-linear signal routing.

## Observation And Action Encoding

Environment inspection:

- Raw observation space: `Box(shape=(12,))`
- Action space: `MultiBinary(3)`
- Controlled agent: right-side agent
- Reward sign: positive means the NEAT-controlled right agent scored
- Action bits: `[forward, backward, jump]`

Final implementation:

- `obs_mode = augmented`
- `action_mode = table`

Why:

The raw observation was extended with source-based physics features such as ball-player relative position, ball velocity, estimated receive/landing geometry, and incoming-side indicators. Instead of outputting three independent binary actions, the final policy outputs scores over six legal actions and uses argmax. This avoids invalid or self-cancelling actions such as pressing both horizontal directions.

## Report Figures And Artifacts

Insert these into the Google Doc.

Network graph:

`outputs/figures/stage2_attack_lossctrl_v6_screen_g40_network.png`

Activation count chart:

`outputs/figures/stage2_attack_lossctrl_v6_screen_g40_activation_counts.png`

Complexification curves:

`outputs/figures/stage2_attack_lossctrl_v6_screen_g40/complexification.png`

Fitness / score curves:

`outputs/figures/stage2_attack_lossctrl_v6_screen_g40/fitness_score.png`

Activation distribution over training:

`outputs/figures/stage2_attack_lossctrl_v6_screen_g40/activation_distribution.png`

GIF:

`outputs/gifs/stage2_attack_lossctrl_v6_screen_g40_selected.gif`

Method comparison table:

`outputs/report/METHOD_COMPARISON.csv`

Final audit JSONs:

`outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed0_999.json`

`outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed1000_1999.json`

## Suggested Report Structure

### 1. Introduction

Explain the task: evolve a NEAT controller for Neural Slime Volleyball that beats the internal AI. State the important constraints: feed-forward only, topology and weights evolved together, no GA policy conversion or imitation.

### 2. Background: NEAT

Discuss the original NEAT paper:

- NEAT starts from simple networks and complexifies over evolution.
- It evolves both weights and topology.
- It uses historical markings / innovation numbers to align genes during crossover.
- It uses speciation to protect new structural innovations.
- The assignment connects this to later NEAT-like work such as Weight Agnostic Neural Networks, which highlights that evolved topologies and activation choices can encode useful inductive biases.

### 3. Environment Inspection

Describe what was verified in SlimeVolleyGym:

- observation dimension;
- action space;
- controlled side;
- reward sign;
- action mapping;
- rendering/GIF path.

### 4. Method

Describe:

- multi-activation feed-forward NEAT;
- allowed activations: `tanh`, `sigmoid`, `relu`, `gauss`, `sin`, `identity`;
- augmented observations;
- legal action-table output head;
- dense source-based reward terms;
- robust top-k evaluation;
- seed audits;
- staged refinement.

### 5. Training Story

Use the following narrative:

1. `direct_g30` established a clean baseline but failed.
2. Augmented observations and action table fixed representation/action issues.
3. Survival training discovered defensive draw behavior.
4. Attack refinement increased wins but also increased losses.
5. Draw-safe / loss-control refinement found the final balanced policy.
6. Self-play/league and GA-gap refinement were tested but rejected by matched transfer gates.

### 6. Results

Report final full audit table and compare to official GA / teacher:

| Policy | Mean | Win | Draw/win | Lose |
|---|---:|---:|---:|---:|
| Official GA / teacher reference | `~+0.34` | `~30%` | `~95%` | `~5%` |
| Final from-scratch NEAT | `+0.204` | `23.7%` | `91.95%` | `8.05%` |

Interpretation:

The final NEAT policy beats the internal AI on average, but remains below the official GA / teacher reference. The gap appears to be mostly loss-tail control and draw-to-win conversion.

### 7. Network Visualization And Complexification

Insert the network graph and curves. Discuss:

- final topology has 44 nodes and 43 enabled connections;
- activation diversity;
- complexification from tiny baseline to larger heterogeneous network;
- the final network did not collapse to a constant-action policy.

### 8. Ablations And Negative Results

Use `METHOD_COMPARISON.csv`. Emphasize scientific honesty:

- direct baseline failed;
- attack-only improved wins but was too volatile;
- draw-safe route first passed;
- league/self-play ablation did not transfer better;
- final multi-bucket GA-gap refinement also failed matched transfer;
- therefore the selected champion is based on robust full internal-AI audits, not lucky short evaluations.

### 9. Conclusion

State:

From-scratch feed-forward NEAT can solve the assignment target in SlimeVolleyGym when the representation, action mapping, dense reward, robust evaluation, and staged selection pressure are aligned. However, reaching official GA-level performance remains difficult, and the failed GA-gap refinement attempts suggest that further gains require broader search or a more principled transfer-aware self-play/curriculum method.

### 10. Backprop NEAT Extension

Add a separate section after the SlimeVolley result. Explain:

- I implemented a JAX Backprop NEAT toy classifier.
- Evolution searched over compact feed-forward architectures.
- JAX backprop trained the weights for each architecture.
- Circle, XOR, and Spiral were all solved with small networks.
- The result illustrates the prompt's NAS angle: NEAT can search architectures while gradient descent handles differentiable weights.

## Ready-To-Paste Abstract

I implemented a clean from-scratch NEAT training pipeline for Neural Slime Volleyball. The controller is a strictly feed-forward NEAT network: recurrent connections were disabled, while topology, connection weights, and activation functions were evolved. After inspecting the environment API, I used augmented observations and a legal action-table output head, then trained through staged direct internal-AI evolution, survival training, attack refinement, and loss-control selection. The final selected policy, `stage2_attack_lossctrl_v6_screen_g40`, achieved a combined 2,000-episode full internal-AI audit mean score of `+0.204`, with `23.7%` win rate, `91.95%` draw/win rate, and `8.05%` lose rate. The final network contains `44` nodes, `43` enabled connections, and a diverse activation distribution across `gauss`, `identity`, `relu`, `sigmoid`, `sin`, and `tanh`. No GA weights, GA policy conversion, or demonstration training were used.

## Ready-To-Paste NEAT Background Paragraph

The project was based on the original NEAT algorithm of Stanley and Miikkulainen (2002). NEAT evolves neural network weights and topology simultaneously, beginning from simple networks and gradually complexifying them by adding nodes and connections. The algorithm uses historical markings to align genes during crossover and speciation to protect new structures long enough for them to be optimized. These ideas are especially relevant here because the goal is not only to tune a fixed controller, but to discover a compact feed-forward architecture with useful inductive biases for Slime Volleyball.

## Ready-To-Paste Results Paragraph

The final selected policy was `stage2_attack_lossctrl_v6_screen_g40`. On seeds `0-999`, it achieved mean score `+0.202`, win rate `23.4%`, draw/win rate `92.4%`, and lose rate `7.6%`. On a fresh audit over seeds `1000-1999`, it achieved mean score `+0.206`, win rate `24.0%`, draw/win rate `91.5%`, and lose rate `8.5%`. Combining both audits gives a 2,000-episode mean score of `+0.204`, win rate `23.7%`, draw/win rate `91.95%`, and lose rate `8.05%`. This passes the assignment target of positive mean score against the internal AI.

## Ready-To-Paste Ablation Paragraph

The training process included several failed and rejected routes. A naive direct NEAT baseline (`direct_g30`) reached only about `-4.90` mean score and produced a tiny ineffective topology. Augmented observations and action-table outputs enabled a defensive policy that could draw frequently, but did not yet achieve positive robust score. Attack-focused refinement increased wins but also increased losses, showing that score optimization alone was too volatile. The final successful route used draw-safe and loss-control selection to preserve defense while adding attack. Later self-play/league and GA-gap refinements were tested, including a strict multi-bucket parent-paired validation attempt, but these candidates failed matched held-out audits and were not promoted.

## Ready-To-Paste Backprop NEAT Paragraph

I also implemented the Backprop NEAT extension in JAX on the 2D toy classification tasks inspired by the Backprop NEAT reference. In this experiment, evolution mutates the feed-forward architecture by adding nodes, adding or disabling connections, and changing hidden activation functions, while JAX backpropagation trains the weights of each candidate architecture with Adam. A small complexity penalty encourages simple architectures. The final toy classifiers achieved validation accuracy `0.981` on Circle, `1.000` on XOR, and `0.984` on Spiral, using compact networks with only two or three hidden nodes. This demonstrates the architecture-search interpretation of NEAT: topology can be evolved, while differentiable weights can be optimized by gradient descent.

## References To Include

- Kenneth O. Stanley and Risto Miikkulainen. "Evolving Neural Networks Through Augmenting Topologies." Evolutionary Computation, 2002.
- David Ha. "Neural Slime Volleyball" / SlimeVolleyGym project.
- David Ha. "Backprop NEAT: The Grandfather of Neural Architecture Search." Blog post, 2016.
- Adam Gaier and David Ha. "Weight Agnostic Neural Networks." NeurIPS, 2019.
- CodeReclaimers `neat-python`, used as the local NEAT implementation base.
