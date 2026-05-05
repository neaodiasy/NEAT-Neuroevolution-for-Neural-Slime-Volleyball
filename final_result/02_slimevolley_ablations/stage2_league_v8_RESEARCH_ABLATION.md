# Research Ablation: Champion-Centered League V8

`stage2_league_v8_screen_g30` tested a self-play / league-inspired auxiliary objective. It should not replace the current champion, but it is useful evidence for the report.

## Method

The candidate started from the current champion `stage2_attack_lossctrl_v6_screen_g40`.

Primary objective:

- full internal AI performance, using the same matched audit gate as previous refinement runs.

Auxiliary league opponents:

- safe champion: `stage2_attack_drawsafe_v2_g80`
- attack champion: `stage2_grid_v5_balanced_lowhard_g35`
- current loss-control champion: `stage2_attack_lossctrl_v6_screen_g40`

The league term was deliberately small and was not allowed to replace the full internal-AI promotion gate.

## Result

Matched internal-AI comparison:

- Parent 0-399 mean: `+0.2075`
- V8 0-399 mean: `+0.1600`
- Parent 1000-1399 mean: `+0.2275`
- V8 1000-1399 mean: `+0.1275`

Final 100-episode eval:

- Mean score: `+0.1700`
- Win rate: `0.17`
- Draw/win rate: `0.95`
- Lose rate: `0.05`

## Interpretation

The league auxiliary pressure produced a more conservative policy with lower loss rate in the final 100-episode sample, but it reduced matched-seed mean score and win rate against the full internal AI. This is exactly why the transfer gate is necessary: a policy can look safer or better on a small final sample while failing matched robust comparison.

## Decision

Reject V8 as the final policy. Keep `stage2_attack_lossctrl_v6_screen_g40` as the current champion.

This run should be included in the report as a self-play/league ablation:

- it demonstrates an advanced training idea;
- it shows awareness of self-play transfer risk;
- it validates the decision to gate all self-play-inspired refinements by full internal-AI audits.

## Artifacts

- Run directory: `outputs/runs/stage2_league_v8_screen_g30`
- Best genome: `outputs/runs/stage2_league_v8_screen_g30/best_genome.pkl`
- Matched eval 0-399: `outputs/evals/stage2_league_v8_screen_g30_seed0_399.json`
- Matched eval 1000-1399: `outputs/evals/stage2_league_v8_screen_g30_seed1000_1399.json`
- Network graph: `outputs/figures/stage2_league_v8_screen_g30_network.png`
- Activation chart: `outputs/figures/stage2_league_v8_screen_g30_activation_counts.png`
- Curves: `outputs/figures/stage2_league_v8_screen_g30/`
- GIF: `outputs/gifs/stage2_league_v8_screen_g30_selected.gif`
