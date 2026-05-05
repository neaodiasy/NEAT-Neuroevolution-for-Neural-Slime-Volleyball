# Reproduce Commands

This folder contains command manifests copied from the actual runs.

## SlimeVolley Final Champion

The exact final refinement command is in:

- `slimevolley_training_command.json`
- `slimevolley_final_commands.json`

The stable final genome is already copied to:

`../01_slimevolley_final/champion/current_best_genome.pkl`

To rerun the final full audit from the project root:

```bash
cd /Users/zhongxin/sakana-task1-clean-neat

/Users/zhongxin/sakana-task1/.venv/bin/python scripts/seed_audit.py \
  --genome outputs/champions/current_best_genome.pkl \
  --seed-start 0 \
  --seed-end 999 \
  --output-prefix outputs/evals/recheck_current_best_seed0_999 \
  --workers 10

/Users/zhongxin/sakana-task1/.venv/bin/python scripts/seed_audit.py \
  --genome outputs/champions/current_best_genome.pkl \
  --seed-start 1000 \
  --seed-end 1999 \
  --output-prefix outputs/evals/recheck_current_best_seed1000_1999 \
  --workers 10
```

To regenerate the GIF:

```bash
cd /Users/zhongxin/sakana-task1-clean-neat

/Users/zhongxin/sakana-task1/.venv/bin/python scripts/make_eval_gif.py \
  --genome outputs/champions/current_best_genome.pkl \
  --seed 8 \
  --output outputs/gifs/recheck_current_best.gif \
  --fps 30 \
  --stride 4
```

## Backprop NEAT / JAX

To rerun the Backprop NEAT toy experiments:

```bash
cd /Users/zhongxin/sakana-task1-clean-neat

/Users/zhongxin/sakana-task1/.venv/bin/python scripts/train_backprop_neat_jax.py \
  --tasks circle xor spiral \
  --population-size 22 \
  --generations 9 \
  --samples 520 \
  --train-steps 140 \
  --seed 7200 \
  --complexity-penalty 0.0025 \
  --output-root outputs/backprop_neat_recheck
```

The final report used a refined Spiral run:

```bash
cd /Users/zhongxin/sakana-task1-clean-neat

/Users/zhongxin/sakana-task1/.venv/bin/python scripts/train_backprop_neat_jax.py \
  --tasks spiral \
  --population-size 34 \
  --generations 16 \
  --samples 640 \
  --train-steps 220 \
  --seed 9300 \
  --complexity-penalty 0.0012 \
  --output-root outputs/backprop_neat_spiral_refine_recheck
```

