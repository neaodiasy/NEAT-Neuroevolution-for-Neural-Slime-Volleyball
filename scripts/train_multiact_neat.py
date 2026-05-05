#!/usr/bin/env python
import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import neat

from env_utils import inspect_env, save_json, set_global_seed
from eval_utils import assign_direct_fitness, evaluate_genome
from neat_utils import EvolutionLogger, load_config, resolve_config, save_genome


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", default=None)
    p.add_argument("--config", default=str(ROOT / "configs" / "neat_multiact_free.cfg"))
    args = p.parse_args()

    set_global_seed(args.seed)
    spec = inspect_env(args.seed)
    run_name = args.run_name or f"direct_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "outputs" / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "env_spec.json", spec.__dict__)
    resolved = resolve_config(Path(args.config), run_dir / "resolved_neat.cfg", spec.observation_dim, spec.action_dim)
    shutil.copy2(Path(args.config), run_dir / "config_template.cfg")
    save_json(run_dir / "command.json", {"route": "direct", **vars(args)})

    config = load_config(resolved)
    pop = neat.Population(config)
    pop.add_reporter(neat.StdOutReporter(True))
    pop.add_reporter(neat.Checkpointer(5, filename_prefix=str(run_dir / "checkpoint-")))

    def probe(best):
        ev = evaluate_genome(best, config, [args.seed + 1000, args.seed + 1001, args.seed + 1002], dense=False)
        return {
            "robust_mean_score": ev["mean_score"],
            "robust_draw_win_rate": ev["draw_win_rate"],
            "robust_win_rate": ev["win_rate"],
        }

    pop.add_reporter(EvolutionLogger(run_dir, probe))

    def eval_genomes(genomes, cfg):
        assign_direct_fitness(genomes, cfg, args.seed, args.episodes, dense=True, top_k=4)

    winner = pop.run(eval_genomes, args.generations)
    save_genome(run_dir / "best_genome.pkl", winner, config)
    final = evaluate_genome(winner, config, list(range(args.seed, args.seed + 20)), dense=False)
    save_json(run_dir / "final_eval_20.json", final)
    print("RUN_DIR", run_dir)
    print("FINAL", final)


if __name__ == "__main__":
    main()
