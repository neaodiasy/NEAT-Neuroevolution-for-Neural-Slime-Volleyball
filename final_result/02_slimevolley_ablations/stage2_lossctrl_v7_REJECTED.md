# Rejected Candidate: Stage2 Loss-Control V7 Frontier Screen

`stage2_lossctrl_v7_frontier_screen_g40` should not replace the current champion.

## Why

Its final 100-episode eval looked strong, but matched seed-range audit was worse than the parent champion:

- Parent 0-399 mean: `+0.2075`
- V7 0-399 mean: `+0.1075`
- Parent 1000-1399 mean: `+0.2275`
- V7 1000-1399 mean: `+0.1550`

Loss rate also increased:

- Parent 0-399 lose rate: `0.065`
- V7 0-399 lose rate: `0.0975`
- Parent 1000-1399 lose rate: `0.085`
- V7 1000-1399 lose rate: `0.09`

## Decision

Keep `stage2_attack_lossctrl_v6_screen_g40` as current champion.

Stable champion genome:

- `outputs/champions/current_best_genome.pkl`

V7 can be kept as a negative result showing why matched seed-range screening is necessary.
