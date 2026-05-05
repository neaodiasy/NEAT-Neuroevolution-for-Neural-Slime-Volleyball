"""NEAT helpers: config resolution, genome statistics, persistence."""

from __future__ import annotations

import csv
import pickle
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import neat


def resolve_config(template_path: Path, output_path: Path, num_inputs: int, num_outputs: int, replacements=None) -> Path:
    text = template_path.read_text(encoding="utf-8")
    text = text.replace("__NUM_INPUTS__", str(num_inputs)).replace("__NUM_OUTPUTS__", str(num_outputs))
    for key, value in (replacements or {}).items():
        text = text.replace(f"__{key}__", str(value))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return output_path


def load_config(config_path: Path):
    return neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_path),
    )


def make_network(genome, config):
    return neat.nn.FeedForwardNetwork.create(genome, config)


def genome_stats(genome) -> Dict[str, object]:
    enabled = [c for c in genome.connections.values() if c.enabled]
    counts = Counter(node.activation for node in genome.nodes.values())
    return {
        "nodes": int(len(genome.nodes)),
        "enabled_connections": int(len(enabled)),
        "total_connections": int(len(genome.connections)),
        "activation_counts": dict(sorted(counts.items())),
    }


def save_genome(path: Path, genome, config=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump({"genome": genome, "config": config}, f)


def load_genome(path: Path):
    with path.open("rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict) and "genome" in data:
        return data["genome"], data.get("config")
    return data, None


def append_csv(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


class EvolutionLogger(neat.reporting.BaseReporter):
    def __init__(self, run_dir: Path, probe_fn=None):
        self.run_dir = run_dir
        self.probe_fn = probe_fn
        self.generation = -1
        self.history_path = run_dir / "history.csv"

    def start_generation(self, generation):
        self.generation = generation

    def __getstate__(self):
        state = self.__dict__.copy()
        state["probe_fn"] = None
        return state

    def post_evaluate(self, config, population, species, best_genome):
        fitnesses = [g.fitness for g in population.values() if g.fitness is not None]
        row = {
            "generation": self.generation,
            "best_fitness": max(fitnesses) if fitnesses else None,
            "mean_fitness": sum(fitnesses) / len(fitnesses) if fitnesses else None,
            "species_count": len(species.species),
            **genome_stats(best_genome),
        }
        row["activation_counts"] = str(row["activation_counts"])
        if self.probe_fn is not None:
            row.update(self.probe_fn(best_genome))
        append_csv(self.history_path, row)


def top_genomes(genomes: Iterable[Tuple[int, object]], k: int) -> List[Tuple[int, object]]:
    return sorted(genomes, key=lambda item: item[1].fitness if item[1].fitness is not None else -1e9, reverse=True)[:k]
