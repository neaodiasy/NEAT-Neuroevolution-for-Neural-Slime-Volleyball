# NEAT Neuroevolution for Neural Slime Volleyball

This repository contains a clean, reproducible NEAT neuroevolution project with two parts:

1. A strictly feed-forward NEAT agent trained from scratch for Neural Slime Volleyball.
2. A Backprop-NEAT style JAX experiment on Circle, XOR, and Spiral toy classification datasets.

No official GA policy weights, GA-to-NEAT conversion, teacher actions, or demonstration imitation are used.

## Highlights

### SlimeVolley NEAT

Final selected champion:

`stage2_attack_lossctrl_v6_screen_g40`

Full internal-AI audit over 2,000 fixed-seed episodes:

| Seeds | Mean score | Win rate | Draw/win rate | Lose rate |
|---|---:|---:|---:|---:|
| `0-999` | `+0.202` | `23.4%` | `92.4%` | `7.6%` |
| `1000-1999` | `+0.206` | `24.0%` | `91.5%` | `8.5%` |
| Combined | `+0.204` | `23.7%` | `91.95%` | `8.05%` |

Final topology:

- `44` nodes
- `43` enabled connections
- activation counts: `gauss:5`, `identity:7`, `relu:4`, `sigmoid:10`, `sin:11`, `tanh:7`

Key artifacts:

- Final package: [`final_result/`](final_result)
- Winning GIF: [`final_result/01_slimevolley_final/gif/current_best_seed1324_win_score4.gif`](final_result/01_slimevolley_final/gif/current_best_seed1324_win_score4.gif)
- Network graph: [`final_result/01_slimevolley_final/figures/stage2_attack_lossctrl_v6_screen_g40_network.png`](final_result/01_slimevolley_final/figures/stage2_attack_lossctrl_v6_screen_g40_network.png)
- Seed audits: [`final_result/01_slimevolley_final/evaluations/`](final_result/01_slimevolley_final/evaluations)

### Backprop-NEAT / JAX

Architectures are evolved with NEAT-like feed-forward topology mutations; weights are trained with JAX backpropagation and Adam.

| Dataset | Validation accuracy | Hidden nodes | Enabled connections |
|---|---:|---:|---:|
| Circle | `0.981` | `3` | `8` |
| XOR | `1.000` | `3` | `7` |
| Spiral | `0.984` | `2` | `9` |

Artifacts:

- Summary: [`final_result/00_report_materials/BACKPROP_NEAT_SUMMARY.md`](final_result/00_report_materials/BACKPROP_NEAT_SUMMARY.md)
- Decision boundaries and architectures: [`final_result/03_backprop_neat_jax/`](final_result/03_backprop_neat_jax)

## Repository Layout

```text
configs/                 NEAT config files.
src/                     Core implementation modules.
scripts/                 Training, evaluation, visualization, and audit scripts.
final_result/            Curated final report package and artifacts.
```

Important code map:

[`final_result/04_key_code/KEY_CODE_MAP.md`](final_result/04_key_code/KEY_CODE_MAP.md)

## Installation

The project was developed with Python 3.9.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The SlimeVolley environment is based on the original `slimevolleygym` package. If installation from PyPI is unavailable in your environment, install it from the upstream repository:

```bash
pip install git+https://github.com/hardmaru/slimevolleygym.git
```

## Reproduce Key Results

### SlimeVolley seed audit

```bash
python scripts/seed_audit.py \
  --genome final_result/01_slimevolley_final/champion/current_best_genome.pkl \
  --seed-start 0 \
  --seed-end 999 \
  --output-prefix outputs/evals/recheck_current_best_seed0_999 \
  --workers 8

python scripts/seed_audit.py \
  --genome final_result/01_slimevolley_final/champion/current_best_genome.pkl \
  --seed-start 1000 \
  --seed-end 1999 \
  --output-prefix outputs/evals/recheck_current_best_seed1000_1999 \
  --workers 8
```

### SlimeVolley GIF

```bash
python scripts/make_eval_gif.py \
  --genome final_result/01_slimevolley_final/champion/current_best_genome.pkl \
  --seed 1324 \
  --output outputs/gifs/current_best_seed1324_win_score4.gif \
  --fps 30 \
  --stride 4
```

### Backprop-NEAT / JAX toy tasks

```bash
python scripts/train_backprop_neat_jax.py \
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
python scripts/train_backprop_neat_jax.py \
  --tasks spiral \
  --population-size 34 \
  --generations 16 \
  --samples 640 \
  --train-steps 220 \
  --seed 9300 \
  --complexity-penalty 0.0012 \
  --output-root outputs/backprop_neat_spiral_refine_recheck
```

## Notes On Method

- All SlimeVolley networks are strictly feed-forward.
- The final SlimeVolley policy uses augmented observations and a legal action-table output head.
- Training used shaped rewards for search, but final evaluation uses true game score against the internal AI.
- Candidate policies were promoted only after fixed-seed audits.
- Several self-play, league, and GA-gap refinements were tested but rejected when they failed matched transfer checks.

## References

- Stanley and Miikkulainen, 2002, *Evolving Neural Networks Through Augmenting Topologies*.
- Ha, *Neural Slime Volleyball* / `slimevolleygym`.
- Ha, 2016, *Backprop NEAT: The Grandfather of Neural Architecture Search*.
- Gaier and Ha, 2019, *Weight Agnostic Neural Networks*.
- `neat-python`.

