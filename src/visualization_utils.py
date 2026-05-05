"""Visualization utilities for NEAT genomes and training history."""

from __future__ import annotations

import ast
import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


ACT_COLORS = {
    "tanh": "#2474A6",
    "sigmoid": "#4DAA57",
    "relu": "#D95F02",
    "gauss": "#8E44AD",
    "sin": "#C0392B",
    "identity": "#6C757D",
}


def draw_genome(genome, config, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    graph = nx.DiGraph()
    labels = {}
    colors = []

    for key in config.genome_config.input_keys:
        graph.add_node(key, layer=0)
        labels[key] = f"in{abs(key)}"
    for key in config.genome_config.output_keys:
        graph.add_node(key, layer=2)
        act = genome.nodes[key].activation
        labels[key] = f"out{key}\\n{act}"
    for key, node in genome.nodes.items():
        if key not in config.genome_config.output_keys:
            graph.add_node(key, layer=1)
            labels[key] = f"h{key}\\n{node.activation}"

    for cg in genome.connections.values():
        if cg.enabled:
            graph.add_edge(cg.key[0], cg.key[1], weight=cg.weight)

    pos = {}
    for layer in [0, 1, 2]:
        nodes = [n for n, d in graph.nodes(data=True) if d.get("layer") == layer]
        if not nodes:
            continue
        ys = np.linspace(1, 0, len(nodes))
        for node, y in zip(nodes, ys):
            pos[node] = (layer, y)

    for node in graph.nodes:
        if node in config.genome_config.input_keys:
            colors.append("#F2F2F2")
        else:
            act = genome.nodes[node].activation
            colors.append(ACT_COLORS.get(act, "#BBBBBB"))

    widths = [0.5 + min(4.0, abs(graph.edges[e]["weight"])) for e in graph.edges]
    edge_colors = ["#2C7BB6" if graph.edges[e]["weight"] >= 0 else "#D7191C" for e in graph.edges]

    plt.figure(figsize=(12, 7))
    nx.draw_networkx_nodes(graph, pos, node_color=colors, node_size=950, edgecolors="#222222", linewidths=0.8)
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=8)
    nx.draw_networkx_edges(graph, pos, edge_color=edge_colors, width=widths, arrows=True, alpha=0.75)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_history(history_csv: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with history_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    generations = np.asarray([int(float(r["generation"])) for r in rows])

    def values(col):
        result = []
        for row in rows:
            try:
                result.append(float(row[col]))
            except Exception:
                result.append(np.nan)
        return np.asarray(result, dtype=np.float32)

    for cols, name, ylabel in [
        (["best_fitness", "mean_fitness", "robust_mean_score"], "fitness_score", "fitness / score"),
        (["nodes", "enabled_connections", "species_count"], "complexification", "count"),
    ]:
        plt.figure(figsize=(9, 5))
        for col in cols:
            if col in rows[0]:
                plt.plot(generations, values(col), label=col)
        plt.xlabel("generation")
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"{name}.png", dpi=160)
        plt.close()

    if "activation_counts" in rows[0]:
        all_acts = sorted(ACT_COLORS.keys())
        count_rows = []
        for row in rows:
            try:
                counts = ast.literal_eval(row["activation_counts"])
            except Exception:
                counts = {}
            count_rows.append([counts.get(act, 0) for act in all_acts])
        arr = np.asarray(count_rows)
        plt.figure(figsize=(10, 5))
        bottom = np.zeros(len(rows))
        for i, act in enumerate(all_acts):
            plt.bar(generations, arr[:, i], bottom=bottom, label=act, color=ACT_COLORS.get(act))
            bottom += arr[:, i]
        plt.xlabel("generation")
        plt.ylabel("best-genome activation count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "activation_distribution.png", dpi=160)
        plt.close()


def plot_final_activation(genome, output_path: Path) -> None:
    counts = Counter(node.activation for node in genome.nodes.values())
    acts = sorted(ACT_COLORS.keys())
    values = [counts.get(act, 0) for act in acts]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.bar(acts, values, color=[ACT_COLORS[a] for a in acts])
    plt.ylabel("node count")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
