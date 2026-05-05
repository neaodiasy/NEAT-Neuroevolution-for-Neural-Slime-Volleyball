# Current Champion

Current best policy: `stage2_attack_lossctrl_v6_screen_g40`

This is a from-scratch, strictly feed-forward NEAT policy. It does not use GA weights, GA conversion, or demonstration training.

## Main Result

- Seeds `0-999`: mean `+0.202`, win `0.234`, draw/win `0.924`, lose `0.076`
- Seeds `1000-1999`: mean `+0.206`, win `0.240`, draw/win `0.915`, lose `0.085`
- Combined `0-1999`: mean `+0.204`, win `0.237`, draw/win `0.9195`, lose `0.0805`

## Stable Paths

- Genome copy: `outputs/champions/current_best_genome.pkl`
- Genome symlink: `outputs/champions/current_best_genome.link.pkl`
- Manifest: `outputs/champions/current_champion.json`

## Source Artifacts

- Source genome: `outputs/runs/stage2_attack_lossctrl_v6_screen_g40/best_genome.pkl`
- Eval 0-999: `outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed0_999.json`
- Eval 1000-1999: `outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed1000_1999.json`
- Network graph: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40_network.png`
- Activation chart: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40_activation_counts.png`
- Curves: `outputs/figures/stage2_attack_lossctrl_v6_screen_g40/`
- GIF: `outputs/gifs/stage2_attack_lossctrl_v6_screen_g40_selected.gif`

## Next Training Rule

Do not replace this champion without a full matched audit. New experiments should first run a screen against matched seed ranges, then only full-audit or scale if the candidate improves the current champion.

## Rejected Follow-Up

`stage2_lossctrl_v7_frontier_screen_g40` was tested after this champion. It had a strong final 100-episode eval, but failed matched seed-range comparison:

- Parent 0-399 mean: `+0.2075`; V7 0-399 mean: `+0.1075`
- Parent 1000-1399 mean: `+0.2275`; V7 1000-1399 mean: `+0.1550`

Therefore the current champion remains `stage2_attack_lossctrl_v6_screen_g40`.

## Research League Ablation

`stage2_league_v8_screen_g30` tested a champion-centered self-play/league auxiliary objective. It did not replace this champion:

- Parent 0-399 mean: `+0.2075`; V8 0-399 mean: `+0.1600`
- Parent 1000-1399 mean: `+0.2275`; V8 1000-1399 mean: `+0.1275`

V8 is useful as a research ablation because it shows league/self-play pressure was tested but kept subordinate to the full internal-AI transfer gate.
