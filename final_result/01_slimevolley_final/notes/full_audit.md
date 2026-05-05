# Full Audit: Stage2 Attack Loss-Control V6

`stage2_attack_lossctrl_v6_screen_g40` is the current best overall champion. It started from the `stage2_grid_v5_balanced_lowhard_g35` attack champion and used a loss-control balanced refinement objective.

No GA weights, GA conversion, or demonstration data were used.

## Full Internal AI Results

Seeds `0-999`:

- Mean score: `+0.20200000703334808`
- Win rate: `0.234`
- Draw/win rate: `0.924`
- Lose rate: `0.076`
- Score range: `-2` to `+3`

Seeds `1000-1999`:

- Mean score: `+0.20600000023841858`
- Win rate: `0.24`
- Draw/win rate: `0.915`
- Lose rate: `0.085`
- Score range: `-2` to `+4`

Combined `0-1999`:

- Mean score: `+0.20400000363588333`
- Win rate: `0.237`
- Draw/win rate: `0.9195`
- Lose rate: `0.0805`

## Comparison

Previous safe champion, `stage2_attack_drawsafe_v2_g80`:

- Combined `0-1999` mean: `+0.00450000015553087`
- Win rate: `0.101`
- Lose rate: `0.0965`

Previous attack champion, `stage2_grid_v5_balanced_lowhard_g35`:

- Combined `0-1999` mean: `+0.057500001043081284`
- Win rate: `0.1875`
- Lose rate: `0.1415`

Loss-control V6 improves both objectives at once: it has a much higher mean/win rate than the attack champion and a lower lose rate than the safe champion.

## Topology And Activation

- Nodes: `44`
- Enabled connections: `43`
- Total historical connections: `240`
- Activation counts: `gauss: 5`, `identity: 7`, `relu: 4`, `sigmoid: 10`, `sin: 11`, `tanh: 7`

## Artifacts

- Best genome: `outputs/runs/stage2_attack_lossctrl_v6_screen_g40/best_genome.pkl`
- Eval 0-999: `outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed0_999.json`
- Eval 1000-1999: `outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed1000_1999.json`
- Network graph: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40_network.png`
- Activation chart: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40_activation_counts.png`
- Curves: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40/`
- GIF: `outputs/gifs/stage2_attack_lossctrl_v6_screen_g40_selected.gif`

## Next Step

Do not replace this champion without a full matched audit. The next useful iteration is a small frontier search from this genome that tries to increase win rate while enforcing lose rate below `0.08-0.09`.
