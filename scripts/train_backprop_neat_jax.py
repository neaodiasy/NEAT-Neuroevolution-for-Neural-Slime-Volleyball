#!/usr/bin/env python
"""Run Backprop-NEAT style JAX experiments on 2D toy tasks."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from backprop_neat_jax import (  # noqa: E402
    DATASETS,
    evolve_task,
    load_genome,
    plot_decision_boundary,
    plot_history,
    plot_network,
)


def write_markdown_summary(root: Path, rows: list[dict]) -> None:
    report = root / "outputs" / "report" / "BACKPROP_NEAT_SUMMARY.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Backprop NEAT / JAX Toy Classification Summary",
        "",
        "This experiment addresses the Backprop NEAT part of the Task 1 prompt.",
        "Architectures were evolved with NEAT-like feed-forward topology mutations, while each candidate's weights were trained with JAX backpropagation.",
        "No recurrent connections were used.",
        "",
        "## Results",
        "",
        "| Task | Validation accuracy | Validation loss | Hidden nodes | Enabled connections | Artifacts |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        task_dir = f"outputs/backprop_neat/{row['task']}"
        lines.append(
            f"| `{row['task']}` | `{float(row['val_acc']):.3f}` | `{float(row['val_loss']):.3f}` | "
            f"`{row['hidden_nodes']}` | `{row['enabled_connections']}` | `{task_dir}` |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The experiment follows the spirit of Backprop NEAT: evolution searches over small feed-forward architectures, while gradient descent solves the weights for each architecture.",
            "A small complexity penalty was included so that compact architectures are preferred when they classify the dataset well.",
            "The generated plots show the best architecture and decision boundary for each task.",
            "",
            "## References",
            "",
            "- Stanley and Miikkulainen, 2002, *Evolving Neural Networks Through Augmenting Topologies*.",
            "- Ha, 2016, *Backprop NEAT: The Grandfather of Neural Architecture Search*.",
            "- `hardmaru/backprop-neat-js` for the toy task idea: Circle, XOR, and Spiral.",
        ]
    )
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["circle", "xor", "spiral"], choices=sorted(DATASETS))
    parser.add_argument("--seed", type=int, default=7000)
    parser.add_argument("--population-size", type=int, default=30)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--samples", type=int, default=520)
    parser.add_argument("--train-steps", type=int, default=180)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--complexity-penalty", type=float, default=0.003)
    parser.add_argument("--output-root", default=str(ROOT / "outputs" / "backprop_neat"))
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for task_index, task in enumerate(args.tasks):
        task_dir = output_root / task
        task_dir.mkdir(parents=True, exist_ok=True)
        best = evolve_task(
            task,
            task_dir,
            seed=args.seed + task_index * 1000,
            population_size=args.population_size,
            generations=args.generations,
            samples=args.samples,
            train_steps=args.train_steps,
            lr=args.lr,
            complexity_penalty=args.complexity_penalty,
        )
        best = load_genome(task_dir / "best_genome.pkl")
        plot_decision_boundary(best, task_dir / "dataset.npz", task_dir / f"{task}_decision_boundary.png")
        plot_network(best, task_dir / f"{task}_network.png")
        plot_history(task_dir / "history.csv", task_dir / f"{task}_evolution.png")
        summary = json.loads((task_dir / "summary.json").read_text(encoding="utf-8"))
        row = {
            "task": task,
            "val_acc": summary["metrics"]["val_acc"],
            "val_loss": summary["metrics"]["val_loss"],
            "train_acc": summary["metrics"]["train_acc"],
            "hidden_nodes": summary["genome"]["hidden_nodes"],
            "enabled_connections": summary["genome"]["enabled_connections"],
            "nodes": summary["genome"]["nodes"],
            "activation_counts": json.dumps(summary["genome"]["activation_counts"], sort_keys=True),
            "summary": str(task_dir / "summary.json"),
            "network": str(task_dir / f"{task}_network.png"),
            "decision_boundary": str(task_dir / f"{task}_decision_boundary.png"),
            "evolution": str(task_dir / f"{task}_evolution.png"),
        }
        rows.append(row)
        print(json.dumps(row, indent=2, sort_keys=True))

    csv_path = output_root / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_markdown_summary(ROOT, rows)
    print(f"SUMMARY_CSV {csv_path}")
    print(f"REPORT {ROOT / 'outputs' / 'report' / 'BACKPROP_NEAT_SUMMARY.md'}")


if __name__ == "__main__":
    main()

