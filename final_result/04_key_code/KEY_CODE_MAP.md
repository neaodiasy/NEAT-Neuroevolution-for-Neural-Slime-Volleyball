# Key Code Map

This folder contains the important code files to cite or summarize in the report.

## SlimeVolley NEAT

### `src/env_utils.py`

Key role:

- Inspects SlimeVolleyGym.
- Confirms observation/action interface.
- Encodes raw and augmented observations.
- Implements legal action-table mapping.

Report relevance:

Use this to support the claim that observation dimension, action space, reward sign, and action mapping were checked rather than hard-coded blindly.

### `src/reward_utils.py`

Key role:

- Implements dense source-based reward components.
- Includes behavior metrics such as contact proxy, return/clear behavior, movement/action entropy.

Report relevance:

Use this to describe why final score alone was too sparse and how dense feedback was added.

### `src/v2_training_utils.py`

Key role:

- Evaluates NEAT genomes against the internal AI.
- Computes behavior descriptors and fitness components.
- Supports internal survival/attack routes and novelty-style descriptors.

Report relevance:

Use this for the staged training and behavior-diversity description.

### `src/neat_utils.py`

Key role:

- Loads/resolves NEAT configs.
- Saves and loads genomes.
- Computes node/connection/activation statistics.

Report relevance:

Use this for topology and activation-count reporting.

### `src/eval_utils.py`

Key role:

- Runs official-style evaluation episodes.
- Produces mean score, win rate, draw/win rate, lose rate, and topology stats.

Report relevance:

Use this for final evaluation methodology.

### `src/visualization_utils.py`

Key role:

- Draws final genome graph.
- Plots activation counts and evolution curves.

Report relevance:

Use this for network visualization and complexification figures.

### `scripts/refine_elite_neat.py`

Key role:

- Main staged refinement loop used after initial NEAT training.
- Starts from a promising NEAT genome and mutates/evaluates elite variants.
- Supports draw-safe, balanced, parent-paired, and multi-bucket validation modes.

Report relevance:

Use this to explain attack/loss-control refinement and why final candidates were gated by robust validation.

### `scripts/run_drawsafe_refinement_pipeline.py`

Key role:

- One-command pipeline for refinement, seed audit, GIF, and summary generation.

Report relevance:

Use this as reproducibility evidence.

### `scripts/seed_audit.py`

Key role:

- Runs fixed-seed audits over large seed ranges.

Report relevance:

Use this to support the `0-999` and `1000-1999` robust audit results.

### `scripts/make_eval_gif.py`

Key role:

- Renders NEAT vs internal AI GIF.

Report relevance:

Required by the prompt.

### `configs/neat_survival_aug_table_v6.cfg`

Key role:

- Final SlimeVolley NEAT config family.
- Feed-forward only.
- Multi-activation options.
- Structural mutation settings.

Report relevance:

Use this to support claims about feed-forward NEAT, activation mutation, and topology mutation.

## Backprop NEAT / JAX

### `src/backprop_neat_jax.py`

Key role:

- Implements the Backprop NEAT toy experiment.
- Defines feed-forward DAG genomes.
- Mutates architectures by adding nodes/connections and changing activations.
- Uses JAX backpropagation and Adam to train weights for each candidate.
- Generates Circle/XOR/Spiral datasets and plots.

Report relevance:

This is the main code to cite for the Backprop NEAT/JAX part.

### `scripts/train_backprop_neat_jax.py`

Key role:

- Runs Circle, XOR, and Spiral toy experiments.
- Saves summaries, decision boundaries, network graphs, and evolution curves.

Report relevance:

Use this as reproducibility evidence for the Backprop NEAT results.

