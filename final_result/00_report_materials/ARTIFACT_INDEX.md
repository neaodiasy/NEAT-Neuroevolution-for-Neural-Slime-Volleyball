# Artifact Index

## Selected Final Champion

- Stable genome copy: `outputs/champions/current_best_genome.pkl`
- Champion manifest: `outputs/champions/current_champion.json`
- Champion notes: `outputs/champions/CURRENT_CHAMPION.md`
- Source run: `outputs/runs/stage2_attack_lossctrl_v6_screen_g40/`
- Source genome: `outputs/runs/stage2_attack_lossctrl_v6_screen_g40/best_genome.pkl`

## Final Evaluation

- Audit 0-999 JSON: `outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed0_999.json`
- Audit 0-999 CSV: `outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed0_999.csv`
- Audit 1000-1999 JSON: `outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed1000_1999.json`
- Audit 1000-1999 CSV: `outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed1000_1999.csv`
- Full audit note: `outputs/refinement_sessions/stage2_attack_lossctrl_v6_screen/full_audit.md`

## Visualizations

- Final network graph: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40_network.png`
- Final activation chart: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40_activation_counts.png`
- Complexification curves: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40/complexification.png`
- Fitness/score curves: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40/fitness_score.png`
- Activation distribution over training: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40/activation_distribution.png`
- Evaluation GIF: `outputs/gifs/stage2_attack_lossctrl_v6_screen_g40_selected.gif`

## Ablations And Negative Results

- Direct baseline diagnosis: `outputs/runs/direct_g30/diagnosis.md`
- First passing draw-safe policy: `outputs/runs/stage2_attack_drawsafe_v2_g80/diagnosis.md`
- Attack champion full audit: `outputs/refinement_sessions/stage2_grid_v5_grid/full_audit_balanced_lowhard.md`
- Rejected V7 follow-up: `outputs/refinement_sessions/stage2_lossctrl_v7_frontier_screen/REJECTED.md`
- League/self-play ablation: `outputs/refinement_sessions/stage2_league_v8_screen/RESEARCH_ABLATION.md`
- Final GA-gap refinement rejection: `outputs/refinement_sessions/stage3_multibucket_paired_v4/REJECTED.md`

## Tables

- Method comparison CSV: `outputs/report/METHOD_COMPARISON.csv`
- GA gap refinement plan: `outputs/report/GA_GAP_REFINEMENT_PLAN.md`
- Backprop NEAT/JAX summary: `outputs/report/BACKPROP_NEAT_SUMMARY.md`
- Backprop NEAT/JAX final CSV: `outputs/backprop_neat/final_summary.csv`

## Backprop NEAT / JAX Toy Tasks

- Script: `scripts/train_backprop_neat_jax.py`
- Core module: `src/backprop_neat_jax.py`
- Circle decision boundary: `outputs/backprop_neat/circle/circle_decision_boundary.png`
- Circle network: `outputs/backprop_neat/circle/circle_network.png`
- XOR decision boundary: `outputs/backprop_neat/xor/xor_decision_boundary.png`
- XOR network: `outputs/backprop_neat/xor/xor_network.png`
- Spiral decision boundary: `outputs/backprop_neat/spiral_refined/spiral_decision_boundary.png`
- Spiral network: `outputs/backprop_neat/spiral_refined/spiral_network.png`
