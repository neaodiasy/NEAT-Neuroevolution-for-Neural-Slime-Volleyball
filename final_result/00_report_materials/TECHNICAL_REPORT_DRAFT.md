# NEAT Neuroevolution for Neural Slime Volleyball

## One-Paragraph Summary

I built a clean, reproducible NEAT training pipeline for Neural Slime Volleyball and trained a strictly feed-forward, from-scratch NEAT controller against the built-in internal AI. The final selected policy is `stage2_attack_lossctrl_v6_screen_g40`. It uses augmented observations, a legal action-table output head, multi-activation free-topology NEAT, robust seed audits, and staged refinement. On a 2,000-episode full internal-AI audit, it achieved a combined mean score of `+0.204`, win rate `23.7%`, draw/win rate `91.95%`, and lose rate `8.05%`. No GA weights, GA policy conversion, or demonstration training were used.

## Task And Constraints

The task was to evolve a NEAT network to play Neural Slime Volleyball against the environment's internal AI. I enforced the following constraints:

- The controller is a strictly feed-forward neural network.
- Recurrent connections were not used.
- The policy was trained from scratch with NEAT; no official GA policy weights were converted into a genome.
- GA demonstrations and teacher-action imitation were not used.
- Final selection was based on full internal-AI evaluation, not self-play score alone.
- All major runs saved configs, commands, histories, genomes, evaluations, visualizations, and diagnostics.

## Environment Inspection

Before training, I inspected the SlimeVolleyGym API instead of hard-coding assumptions.

- The controlled agent is the right-side agent.
- Rewards are from the right-agent perspective; positive reward means the NEAT-controlled agent scored.
- The raw observation shape is `Box(shape=(12,))`.
- The environment mirrors observations into each agent's perspective.
- The action space is `MultiBinary(3)`, interpreted as `[forward, backward, jump]`.
- The environment exposes an action table with six legal actions: no-op, forward, forward+jump, jump, backward+jump, backward.
- Pressing both horizontal bits cancels horizontal movement, so I moved from naive thresholded binary actions to a table-action output head.

The final controller uses:

- `obs_mode = augmented`: the raw 12-dimensional observation plus source-based physics features such as relative ball/player position, velocity, estimated landing region, receive error, and incoming-side flags.
- `action_mode = table`: the NEAT network outputs six action scores and selects the legal action by argmax.

This reduced invalid-action collapse while keeping the policy fully feed-forward and evolved by NEAT.

## NEAT Setup

The final pipeline used multi-activation, free-topology NEAT:

- Allowed activation functions: `tanh`, `sigmoid`, `relu`, `gauss`, `sin`, and `identity`.
- Structural mutation included adding nodes and connections.
- Activation mutation was enabled.
- Speciation and historical markings came from `neat-python`.
- I tracked node count, enabled connection count, activation distribution, behavior metrics, best/mean fitness, robust score, and seed-audit outcomes.

The final champion has:

- Nodes: `44`
- Enabled connections: `43`
- Total historical connections: `240`
- Activation counts: `gauss: 5`, `identity: 7`, `relu: 4`, `sigmoid: 10`, `sin: 11`, `tanh: 7`

This is a genuinely complexified NEAT topology, not a tiny fixed MLP.

## Training Route

### 1. Direct Internal-AI Baseline

The first clean baseline, `direct_g30`, was intentionally simple. It confirmed that the code ran, but it did not learn to play:

- 100-episode mean score: about `-4.90`
- Win rate: `0`
- Topology stayed tiny, around 4 nodes and 11 enabled connections.

Diagnosis:

- The reward signal was too sparse.
- Many policies collapsed to near-constant actions.
- The initial action mapping was too weak.
- Complexification was not being protected strongly enough by useful selection pressure.

This baseline was useful because it exposed the failure modes that later runs targeted.

### 2. Augmented Observations And Legal Action Table

I then introduced augmented observations and action-table outputs. This was the first major search-space correction.

`survival_aug_table_v5_g60` improved movement/contact behavior but still lost most games:

- 100-episode mean score: `-3.64`
- Final topology: 19 nodes, 46 enabled connections

`survival_aug_table_v6_g180` reached a defensive draw plateau:

- 100-episode mean score: `0.0`
- 100-episode win rate: `5%`
- 100-episode draw/win rate: `95%`
- 0-999 seed audit mean: `-0.02`

This showed that NEAT could learn stable defense, but not yet a positive robust score.

### 3. Staged Attack Refinement

I refined the defensive policy into an attack-capable policy. A first attack attempt increased wins but broke defense:

- `stage2_attack_v1_g80`, 0-999 audit mean: `-0.215`
- Win rate: `32.8%`
- Lose rate: `41.2%`

This was an important negative result: simply rewarding attack produced a volatile policy.

### 4. Draw-Safe Selection

I added draw-safe validation selection, which allowed attack improvements only if the policy stayed under a loss-rate cap.

`stage2_attack_drawsafe_v2_g80` was the first policy to pass:

- 100-episode mean: `+0.06`
- 0-999 audit mean: `+0.007`
- 0-999 win rate: `10.2%`
- 0-999 lose rate: `9.7%`

This policy was still only barely positive, but it proved that staged NEAT refinement could beat the internal AI.

### 5. Screen-First Refinement

To avoid wasting long runs on misleading candidates, I introduced a screen-first protocol:

- Train a small refinement.
- Compare it against the parent on matched seed ranges.
- Only run full audits when the matched screen improves.

This prevented two misleading candidates from replacing the champion:

- `stage2_lossctrl_v7_frontier_screen_g40`: final 100 looked strong, but matched audit regressed.
- `stage2_league_v8_screen_g30`: league auxiliary made the policy more conservative, but internal-AI transfer dropped.

### 6. Attack Champion And Loss-Control Champion

The screen grid found `stage2_grid_v5_balanced_lowhard_g35`, an attack-oriented champion:

- Combined 0-1999 mean: `+0.0575`
- Win rate: `18.75%`
- Lose rate: `14.15%`

This was stronger but too risky. I then ran loss-control refinement from that attack champion.

The final selected policy, `stage2_attack_lossctrl_v6_screen_g40`, improved both attack and safety:

- Combined 0-1999 mean: `+0.204`
- Win rate: `23.7%`
- Draw/win rate: `91.95%`
- Lose rate: `8.05%`

This is the final champion.

## Final Evaluation

Final policy: `stage2_attack_lossctrl_v6_screen_g40`

Seeds `0-999`:

- Mean score: `+0.202`
- Win rate: `23.4%`
- Draw/win rate: `92.4%`
- Lose rate: `7.6%`
- Score range: `-2` to `+3`

Seeds `1000-1999`:

- Mean score: `+0.206`
- Win rate: `24.0%`
- Draw/win rate: `91.5%`
- Lose rate: `8.5%`
- Score range: `-2` to `+4`

Combined `0-1999`:

- Mean score: `+0.204`
- Win rate: `23.7%`
- Draw/win rate: `91.95%`
- Lose rate: `8.05%`

This comfortably passes the target criterion `mean_score > 0` against the internal AI.

## Comparison To Official GA / Teacher

The official GA / teacher policy is still stronger than the final from-scratch NEAT champion. Using the approximate teacher numbers:

| Policy | Mean score | Win rate | Draw/win rate | Lose rate |
|---|---:|---:|---:|---:|
| Official GA / teacher | `+0.34` | `30%` | `95%` | `5%` |
| Final NEAT champion | `+0.204` | `23.7%` | `91.95%` | `8.05%` |
| Remaining gap | `+0.136` | `+6.3 pp` | `+3.05 pp` | `-3.05 pp` |

This gap is meaningful but not qualitatively huge. The final NEAT policy already reaches full-length rallies on all audit episodes and wins nearly one quarter of games. The remaining work is therefore not basic competence; it is tail-risk control and draw-to-win conversion:

- reduce the loss tail from about `8%` to about `5%`;
- convert some long draws into wins without increasing losses;
- keep promotion based on paired full-internal seed audits, not short final evaluations.

I did not use the GA policy as a teacher or weight source. A fair next-step plan would continue from the NEAT champion and use hard-loss seed mining, paired validation against the current champion, and stricter draw/win promotion gates. This can plausibly move the policy closer to the official GA numbers while preserving the from-scratch NEAT story.

I attempted this final GA-gap refinement after selecting the champion. The most stringent version, `stage3_multibucket_paired_v4`, used three independent parent-paired validation buckets and required every saved candidate to beat the parent on all buckets. It still failed fixed matched transfer:

- Parent `0-399` mean: `+0.2075`; V4 mean: `+0.1225`
- Parent `1000-1399` mean: `+0.2275`; V4 mean: `+0.1200`
- V4 loss rate increased to about `12-13%` on both matched screens.

Therefore I rejected the V4 candidate and kept `stage2_attack_lossctrl_v6_screen_g40` as the final policy. This is an important negative result: the final report does not promote lucky short-evaluation policies, and all GA-gap attempts remained from-scratch NEAT refinement rather than GA imitation.

## Ablation Summary

| Method | Role | Evaluation | Mean | Win | Draw/Win | Lose | Takeaway |
|---|---|---:|---:|---:|---:|---:|---|
| `direct_g30` | Initial direct baseline | 100 eps | `-4.90` | `0.0` | `0.0` | `1.0` | Scaffold only; did not learn. |
| `survival_aug_table_v6_g180` | Defensive plateau | 0-999 | `-0.020` | `0.037` | `0.943` | `0.057` | Learned defense/draws but not positive robust mean. |
| `stage2_attack_v1_g80` | Attack-only refinement | 0-999 | `-0.215` | `0.328` | `0.588` | `0.412` | More wins but far too many losses. |
| `stage2_attack_drawsafe_v2_g80` | First passing draw-safe policy | 0-999 | `+0.007` | `0.102` | `0.903` | `0.097` | First robust positive mean. |
| `stage2_drawsafe_v3_g60` | Over-conservative refinement | 0-999 | `-0.006` | `0.041` | `0.953` | `0.047` | Reduced losses but suppressed wins. |
| `stage2_grid_v5_balanced_lowhard_g35` | Attack champion | 0-1999 | `+0.058` | `0.188` | `0.859` | `0.142` | Stronger attack, too risky. |
| `stage2_attack_lossctrl_v6_screen_g40` | Final champion | 0-1999 | `+0.204` | `0.237` | `0.920` | `0.081` | Best overall tradeoff. |
| `stage2_league_v8_screen_g30` | League/self-play ablation | matched screen | worse than parent | lower | high | low | Tested league auxiliary, but transfer gate rejected it. |
| `stage3_multibucket_paired_v4` | Final GA-gap refinement | matched screen | worse than parent | lower | lower | higher | Strict multi-bucket paired validation still failed held-out transfer. |

## Self-Play / League Ablation

I also implemented a champion-centered league auxiliary objective inspired by self-play and league training. The candidate was evaluated against archived NEAT opponents:

- a safe champion,
- an attack champion,
- and the current loss-control champion.

The full internal AI remained the primary objective and promotion gate.

`stage2_league_v8_screen_g30` did not replace the final champion:

- Parent 0-399 mean: `+0.2075`; V8 0-399 mean: `+0.1600`
- Parent 1000-1399 mean: `+0.2275`; V8 1000-1399 mean: `+0.1275`

However, this ablation is useful scientifically. It shows that self-play/league pressure can make the policy more conservative on small final samples, but it can also reduce transfer to the full internal AI. Therefore, all self-play-inspired improvements were gated by matched internal-AI audits.

## What The Network Learned

The final controller appears to combine defensive stability with selective attack:

- It reaches full-length rallies on most seeds.
- It wins about a quarter of games against the full internal AI.
- It keeps loss rate near 8%.
- It uses a diverse set of activation functions, especially `sin`, `sigmoid`, `identity`, and `gauss`.
- The final topology is larger than early policies, indicating real NEAT complexification.

The network did not collapse to a constant-action or tiny topology solution.

## Report Artifacts

Final champion:

- Genome: `outputs/champions/current_best_genome.pkl`
- Manifest: `outputs/champions/current_champion.json`

Evaluation:

- `outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed0_999.json`
- `outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed1000_1999.json`

Visuals:

- Network graph: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40_network.png`
- Activation chart: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40_activation_counts.png`
- Complexification curves: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40/complexification.png`
- GIF: `outputs/gifs/stage2_attack_lossctrl_v6_screen_g40_selected.gif`

Ablations:

- Method comparison table: `outputs/report/METHOD_COMPARISON.csv`
- League ablation: `outputs/refinement_sessions/stage2_league_v8_screen/RESEARCH_ABLATION.md`
- Rejected V7 follow-up: `outputs/refinement_sessions/stage2_lossctrl_v7_frontier_screen/REJECTED.md`

## Scientific Story

The final story is not that a single lucky NEAT run solved the problem. The project evolved through a sequence of diagnoses and controlled interventions:

1. A naive direct NEAT baseline failed because the reward was sparse and the topology did not complexify usefully.
2. Augmented observations and legal action-table outputs fixed major representation/action issues.
3. Survival-focused training discovered a stable defensive draw policy.
4. Attack-focused refinement increased wins but exposed a volatility problem.
5. Draw-safe and loss-control selection converted defense into attack while managing loss rate.
6. Screen-first matched audits prevented misleading small-sample policies from replacing the champion.
7. A league/self-play auxiliary ablation was tested, but rejected by the internal-AI transfer gate.

This gives a clear scientific narrative: NEAT can solve this environment when representation, dense source-based feedback, complexification, robust evaluation, and staged selection pressure are aligned.

## Backprop NEAT / JAX Extension

The prompt also asked for a Backprop NEAT-style experiment on 2D toy classification tasks. I implemented this as a separate JAX module:

- Core module: `src/backprop_neat_jax.py`
- Runner: `scripts/train_backprop_neat_jax.py`
- Output directory: `outputs/backprop_neat/`

This experiment follows the Backprop NEAT idea: evolution searches over small feed-forward architectures, while gradient descent trains the weights of each architecture. Genomes are directed acyclic feed-forward graphs with two inputs and one binary-classification output. Mutations can add connections, split a connection to add a hidden node, disable a connection, or change a hidden node's differentiable activation function. For each candidate architecture, I trained weights and biases with JAX backpropagation and Adam. A small complexity penalty favored simpler architectures.

Results:

| Task | Validation accuracy | Validation loss | Hidden nodes | Enabled connections |
|---|---:|---:|---:|---:|
| Circle | `0.981` | `0.066` | `3` | `8` |
| XOR | `1.000` | `0.017` | `3` | `7` |
| Spiral | `0.984` | `0.054` | `2` | `9` |

Backprop NEAT artifacts:

- Circle boundary: `outputs/backprop_neat/circle/circle_decision_boundary.png`
- Circle network: `outputs/backprop_neat/circle/circle_network.png`
- XOR boundary: `outputs/backprop_neat/xor/xor_decision_boundary.png`
- XOR network: `outputs/backprop_neat/xor/xor_network.png`
- Spiral boundary: `outputs/backprop_neat/spiral_refined/spiral_decision_boundary.png`
- Spiral network: `outputs/backprop_neat/spiral_refined/spiral_network.png`

This gives a second, smaller demonstration of NEAT-like architecture search. In the SlimeVolley part, both topology and weights were evolved. In the Backprop NEAT part, the architecture was evolved while weights were optimized by gradient descent, connecting the assignment to the "grandfather of neural architecture search" framing.
