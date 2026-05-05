# GA Gap Refinement Plan

## Current Gap

The selected NEAT champion, `stage2_attack_lossctrl_v6_screen_g40`, passes the target but is still below the official GA / teacher reference.

| Policy | Mean score | Win rate | Draw/win rate | Lose rate |
|---|---:|---:|---:|---:|
| Official GA / teacher | `+0.34` | `30%` | `95%` | `5%` |
| Current NEAT champion | `+0.204` | `23.7%` | `91.95%` | `8.05%` |
| Gap | `+0.136` | `+6.3 pp` | `+3.05 pp` | `-3.05 pp` |

This is a refinement problem, not a from-scratch learning problem. The policy already draws or wins most games and wins nearly one quarter of full internal-AI games. The next target is to reduce the loss tail while converting draws into wins.

## Constraints

- Do not convert official GA weights into a NEAT genome.
- Do not use official GA demonstrations or teacher actions.
- Keep the final controller as one strictly feed-forward NEAT network.
- Promote candidates only through full internal-AI evaluation.

## Most Promising Next Route

Run a Stage 3 loss-tail refinement from the current champion:

1. Mine hard seeds from the current champion's losing seeds.
2. Train with a mixed seed schedule: known hard seeds, fresh hard-range seeds, and random seeds.
3. Use balanced validation with stricter gates:
   - target draw/win at least `0.93`;
   - target win rate at least `0.24`;
   - target lose rate at most `0.075` in screen runs;
   - final promotion should aim for lose rate near `0.05`.
4. Increase score pressure enough to convert draws into wins, but keep a large lose-rate violation penalty.
5. Compare every candidate against the current champion on matched seed buckets before running expensive full audits.

## Recommended Scale-Up Command

This command is designed for a 10-core Mac and should be more meaningful than a broad exploratory run:

```bash
cd /Users/zhongxin/sakana-task1-clean-neat

/Users/zhongxin/sakana-task1/.venv/bin/python scripts/run_drawsafe_refinement_pipeline.py \
  --session-name stage3_ga_gap_loss_tail_v1 \
  --start-genome /Users/zhongxin/sakana-task1-clean-neat/outputs/champions/current_best_genome.pkl \
  --parent-audit-csv /Users/zhongxin/sakana-task1-clean-neat/outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed0_999.csv \
  --parent-fresh-audit-csv /Users/zhongxin/sakana-task1-clean-neat/outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed1000_1999.csv \
  --config /Users/zhongxin/sakana-task1-clean-neat/configs/neat_survival_aug_table_v6.cfg \
  --budget-mode medium \
  --workers 10 \
  --seed 43000 \
  --generations 70 \
  --pop-size 220 \
  --elite-size 44 \
  --score-elite-size 22 \
  --episodes 8 \
  --validation-top-k 36 \
  --validation-episodes 96 \
  --final-eval-episodes 100 \
  --hard-seed-ratio 0.45 \
  --validation-hard-ratio 0.40 \
  --validation-selection-mode balanced \
  --max-lose-rate 0.075 \
  --min-draw-win-rate 0.93 \
  --min-win-rate 0.24 \
  --lose-rate-penalty 2.5 \
  --lose-rate-violation-penalty 14.0 \
  --draw-win-bonus 0.16 \
  --draw-win-violation-penalty 6.0 \
  --win-rate-bonus 1.8 \
  --win-rate-violation-penalty 10.0 \
  --score-weight-selection 145.0 \
  --novelty-weight 1.5 \
  --mutation-passes 1 \
  --post-audit-start 0 \
  --post-audit-end 399 \
  --post-fresh-audit-start 1000 \
  --post-fresh-audit-end 1399 \
  --max-hours 6.0 \
  --heartbeat 60
```

## Promotion Rule

Only promote this Stage 3 candidate if it beats the current champion on both matched screens:

- known screen `0-399`;
- fresh screen `1000-1399`.

For final replacement, prefer:

- combined `0-1999` mean score higher than `+0.204`;
- draw/win rate at least `92%`, ideally `94-95%`;
- lose rate below `8.05%`, ideally near `5-6%`;
- win rate closer to `30%`.

## If It Fails

- If win rate rises but lose rate rises too, increase `--lose-rate-violation-penalty` and lower `--score-weight-selection`.
- If lose rate improves but win rate collapses, relax `--max-lose-rate` to `0.085` and increase `--win-rate-bonus`.
- If matched known seeds improve but fresh seeds regress, lower `--hard-seed-ratio` to `0.30` and increase `--validation-episodes`.
- If topology bloats without score improvement, lower mutation pressure and keep promotion based on matched full-internal audits.

