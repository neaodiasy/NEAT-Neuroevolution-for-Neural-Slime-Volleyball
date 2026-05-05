# Final Push: Multi-Bucket Parent-Paired Refinement

This is the last recommended training attempt before finalizing the report. It does not use GA weights, GA conversion, or demonstrations.

The key change from previous Stage 3 attempts is multi-bucket parent-paired validation:

- every generation uses three independent shared validation buckets;
- every candidate is compared against the current champion on the same seeds;
- a candidate is saved only if it passes the paired gate on all buckets;
- if no candidate passes, the parent champion remains the saved best.

## Command

```bash
cd /Users/zhongxin/sakana-task1-clean-neat

/Users/zhongxin/sakana-task1/.venv/bin/python scripts/run_drawsafe_refinement_pipeline.py \
  --session-name stage3_multibucket_paired_v4 \
  --start-genome /Users/zhongxin/sakana-task1-clean-neat/outputs/champions/current_best_genome.pkl \
  --parent-audit-csv /Users/zhongxin/sakana-task1-clean-neat/outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed0_999.csv \
  --parent-fresh-audit-csv /Users/zhongxin/sakana-task1-clean-neat/outputs/evals/stage2_attack_lossctrl_v6_screen_g40_seed1000_1999.csv \
  --config /Users/zhongxin/sakana-task1-clean-neat/configs/neat_survival_aug_table_v6.cfg \
  --budget-mode medium \
  --workers 10 \
  --seed 47000 \
  --generations 34 \
  --pop-size 180 \
  --elite-size 36 \
  --score-elite-size 16 \
  --episodes 6 \
  --validation-top-k 16 \
  --validation-episodes 48 \
  --final-eval-episodes 100 \
  --hard-seed-ratio 0.22 \
  --validation-hard-ratio 0.20 \
  --validation-selection-mode balanced \
  --max-lose-rate 0.08 \
  --min-draw-win-rate 0.925 \
  --min-win-rate 0.22 \
  --lose-rate-penalty 3.0 \
  --lose-rate-violation-penalty 16.0 \
  --draw-win-bonus 0.16 \
  --draw-win-violation-penalty 7.0 \
  --win-rate-bonus 1.45 \
  --win-rate-violation-penalty 8.0 \
  --score-weight-selection 105.0 \
  --novelty-weight 0.8 \
  --mutation-passes 1 \
  --parent-paired-validation \
  --shared-validation-seeds \
  --validation-buckets 3 \
  --paired-require-all-buckets \
  --paired-min-mean-delta -0.025 \
  --paired-min-win-delta -0.025 \
  --paired-min-draw-win-delta 0.0 \
  --paired-max-lose-delta 0.0 \
  --paired-mean-delta-weight 3.0 \
  --paired-win-delta-bonus 2.0 \
  --paired-draw-win-delta-bonus 1.5 \
  --paired-lose-delta-penalty 22.0 \
  --post-audit-start 0 \
  --post-audit-end 399 \
  --post-fresh-audit-start 1000 \
  --post-fresh-audit-end 1399 \
  --max-hours 6.0 \
  --heartbeat 60
```

## Promotion Rule

Promote only if:

- `0-399` matched mean beats `+0.2075`;
- `1000-1399` matched mean beats `+0.2275`;
- lose rate does not rise relative to the current champion on both screens.

If this does not pass, keep `stage2_attack_lossctrl_v6_screen_g40` as the final champion and write the report with Stage 3 as a rejected GA-gap refinement study.

