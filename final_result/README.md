# Final Result Package

This folder collects the materials most likely needed for the final Task 1 report.

## What Is Included

### `00_report_materials/`

Report drafts and writing guides:

- `TECHNICAL_REPORT_DRAFT.md`: main technical report draft.
- `REPORT_WRITING_PACK.md`: checklist, suggested report structure, ready-to-paste paragraphs.
- `BACKPROP_NEAT_SUMMARY.md`: Backprop NEAT/JAX toy classification summary.
- `METHOD_COMPARISON.csv`: SlimeVolley method/ablation comparison table.
- `ARTIFACT_INDEX.md`: index of important artifacts.

### `01_slimevolley_final/`

Final Neural Slime Volleyball result:

- `champion/current_best_genome.pkl`: final selected NEAT genome.
- `champion/current_champion.json`: final result manifest.
- `evaluations/`: full internal-AI seed audits.
- `figures/`: final network graph, activation chart, complexification curves.
- `gif/`: NEAT agent vs internal AI animations. Prefer `current_best_seed1324_win_score4.gif` in the final report because it is a clear winning rollout.
- `notes/`: final command, history, final eval, full audit notes.

Final champion:

`stage2_attack_lossctrl_v6_screen_g40`

Combined full internal-AI audit over seeds `0-1999`:

- Mean score: `+0.204`
- Win rate: `23.7%`
- Draw/win rate: `91.95%`
- Lose rate: `8.05%`

### `02_slimevolley_ablations/`

Negative results and rejected refinements:

- direct baseline diagnosis;
- rejected V7 follow-up;
- self-play/league ablation;
- final multi-bucket GA-gap refinement rejection.

These are useful for showing scientific honesty and avoiding overclaiming.

### `03_backprop_neat_jax/`

Backprop NEAT / JAX toy classification artifacts:

- Circle / XOR / Spiral decision boundaries.
- Evolved architecture graphs.
- Evolution curves.
- Per-task `summary.json`.
- `final_summary.csv`.

Final validation accuracies:

- Circle: `0.981`
- XOR: `1.000`
- Spiral: `0.984`

### `04_key_code/`

Key source files and scripts that support the report. See:

`04_key_code/KEY_CODE_MAP.md`

### `05_reproduce_commands/`

Commands and command manifests for reproducing the final SlimeVolley result and final refinement attempts.

## What To Put In The Google Doc

Minimum recommended inserts:

1. Final SlimeVolley network graph:
   `01_slimevolley_final/figures/stage2_attack_lossctrl_v6_screen_g40_network.png`
2. SlimeVolley GIF:
   `01_slimevolley_final/gif/current_best_seed1324_win_score4.gif`
3. SlimeVolley complexification curve:
   `01_slimevolley_final/figures/complexification.png`
4. SlimeVolley activation chart:
   `01_slimevolley_final/figures/stage2_attack_lossctrl_v6_screen_g40_activation_counts.png`
5. Backprop NEAT decision boundaries:
   - `03_backprop_neat_jax/circle/circle_decision_boundary.png`
   - `03_backprop_neat_jax/xor/xor_decision_boundary.png`
   - `03_backprop_neat_jax/spiral_refined/spiral_decision_boundary.png`
6. Backprop NEAT evolved architecture graphs:
   - `03_backprop_neat_jax/circle/circle_network.png`
   - `03_backprop_neat_jax/xor/xor_network.png`
   - `03_backprop_neat_jax/spiral_refined/spiral_network.png`

## Important Claim Boundaries

- SlimeVolley final policy is from-scratch feed-forward NEAT.
- No GA weights, GA policy conversion, teacher actions, or GA demonstrations were used.
- In SlimeVolley, topology and weights were evolved.
- In Backprop NEAT, topology was evolved and weights were trained with JAX backpropagation.
- The final SlimeVolley policy beats the internal AI on average, but does not exceed the official GA / teacher reference.
