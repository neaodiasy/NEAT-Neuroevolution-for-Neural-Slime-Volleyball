"""Small Backprop-NEAT style search for 2D toy classification tasks.

The architecture search is NEAT-like: genomes are feed-forward DAGs whose
hidden nodes, connections, and activation functions are mutated. For each
candidate architecture, weights and biases are trained with JAX backpropagation.
This module is intentionally compact and report-oriented rather than a full
replacement for neat-python.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np


ACTIVATIONS = ("tanh", "sigmoid", "relu", "elu", "identity")


@dataclass
class NodeGene:
    node_id: int
    order: float
    activation: str = "tanh"
    bias: float = 0.0


@dataclass
class ConnectionGene:
    src: int
    dst: int
    weight: float
    enabled: bool = True


@dataclass
class ToyGenome:
    nodes: Dict[int, NodeGene] = field(default_factory=dict)
    connections: List[ConnectionGene] = field(default_factory=list)
    next_node_id: int = 3
    fitness: float = -1e9
    metrics: Dict[str, float] = field(default_factory=dict)


def make_minimal_genome(rng: np.random.Generator) -> ToyGenome:
    genome = ToyGenome()
    genome.nodes[0] = NodeGene(0, 0.0, "input", 0.0)
    genome.nodes[1] = NodeGene(1, 0.0, "input", 0.0)
    genome.nodes[2] = NodeGene(2, 1.0, "identity", 0.0)
    genome.connections.append(ConnectionGene(0, 2, float(rng.normal(0.0, 0.7))))
    genome.connections.append(ConnectionGene(1, 2, float(rng.normal(0.0, 0.7))))
    return genome


def enabled_connections(genome: ToyGenome) -> List[ConnectionGene]:
    return [c for c in genome.connections if c.enabled]


def hidden_nodes(genome: ToyGenome) -> List[NodeGene]:
    return [node for node in genome.nodes.values() if node.node_id not in (0, 1, 2)]


def node_sort_key(item: Tuple[int, NodeGene]) -> Tuple[float, int]:
    return (item[1].order, item[0])


def activation_fn(name: str, x):
    if name == "tanh":
        return jnp.tanh(x)
    if name == "sigmoid":
        return jax.nn.sigmoid(x)
    if name == "relu":
        return jax.nn.relu(x)
    if name == "elu":
        return jax.nn.elu(x)
    if name == "identity":
        return x
    raise ValueError(f"unknown activation: {name}")


def pack_params(genome: ToyGenome) -> np.ndarray:
    vals = [c.weight for c in enabled_connections(genome)]
    vals.extend(node.bias for node in sorted(genome.nodes.values(), key=lambda n: (n.order, n.node_id)) if node.node_id not in (0, 1))
    return np.asarray(vals, dtype=np.float32)


def unpack_params(genome: ToyGenome, params: np.ndarray) -> None:
    params = np.asarray(params, dtype=np.float32)
    idx = 0
    for conn in enabled_connections(genome):
        conn.weight = float(params[idx])
        idx += 1
    for node in sorted(genome.nodes.values(), key=lambda n: (n.order, n.node_id)):
        if node.node_id not in (0, 1):
            node.bias = float(params[idx])
            idx += 1


def forward_logits(genome: ToyGenome, params, x):
    conns = enabled_connections(genome)
    node_ids = [node_id for node_id, node in sorted(genome.nodes.items(), key=node_sort_key) if node_id not in (0, 1)]
    bias_offset = len(conns)
    bias_index = {node_id: bias_offset + i for i, node_id in enumerate(node_ids)}
    incoming: Dict[int, List[Tuple[int, int]]] = {node_id: [] for node_id in node_ids}
    for i, conn in enumerate(conns):
        incoming.setdefault(conn.dst, []).append((conn.src, i))

    values = {0: x[:, 0], 1: x[:, 1]}
    for node_id in node_ids:
        node = genome.nodes[node_id]
        s = jnp.ones((x.shape[0],), dtype=jnp.float32) * params[bias_index[node_id]]
        for src, weight_idx in incoming.get(node_id, []):
            s = s + params[weight_idx] * values[src]
        values[node_id] = s if node_id == 2 else activation_fn(node.activation, s)
    return values[2]


def bce_with_logits(logits, y):
    return jnp.mean(jnp.maximum(logits, 0.0) - logits * y + jnp.log1p(jnp.exp(-jnp.abs(logits))))


def train_weights(
    genome: ToyGenome,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    steps: int,
    lr: float,
    l2: float,
) -> Dict[str, float]:
    xtr = jnp.asarray(x_train, dtype=jnp.float32)
    ytr = jnp.asarray(y_train, dtype=jnp.float32)
    xva = jnp.asarray(x_val, dtype=jnp.float32)
    yva = jnp.asarray(y_val, dtype=jnp.float32)
    params = jnp.asarray(pack_params(genome), dtype=jnp.float32)

    def loss_fn(p):
        logits = forward_logits(genome, p, xtr)
        return bce_with_logits(logits, ytr) + l2 * jnp.mean(p * p)

    value_and_grad = jax.jit(jax.value_and_grad(loss_fn))
    m = jnp.zeros_like(params)
    v = jnp.zeros_like(params)
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    for t in range(1, steps + 1):
        _loss, grad = value_and_grad(params)
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        mhat = m / (1.0 - beta1**t)
        vhat = v / (1.0 - beta2**t)
        params = params - lr * mhat / (jnp.sqrt(vhat) + eps)

    val_logits = forward_logits(genome, params, xva)
    train_logits = forward_logits(genome, params, xtr)
    val_loss = float(bce_with_logits(val_logits, yva))
    train_loss = float(bce_with_logits(train_logits, ytr))
    val_pred = np.asarray(jax.nn.sigmoid(val_logits) >= 0.5, dtype=np.float32)
    train_pred = np.asarray(jax.nn.sigmoid(train_logits) >= 0.5, dtype=np.float32)
    val_acc = float(np.mean(val_pred == np.asarray(y_val)))
    train_acc = float(np.mean(train_pred == np.asarray(y_train)))
    unpack_params(genome, np.asarray(params))
    return {
        "train_loss": train_loss,
        "val_loss": val_loss,
        "train_acc": train_acc,
        "val_acc": val_acc,
    }


def has_connection(genome: ToyGenome, src: int, dst: int) -> bool:
    return any(c.src == src and c.dst == dst and c.enabled for c in genome.connections)


def mutate_add_connection(genome: ToyGenome, rng: np.random.Generator) -> bool:
    nodes = list(genome.nodes.values())
    possible = []
    for src in nodes:
        for dst in nodes:
            if dst.node_id in (0, 1) or src.node_id == 2:
                continue
            if src.order < dst.order and not has_connection(genome, src.node_id, dst.node_id):
                possible.append((src.node_id, dst.node_id))
    if not possible:
        return False
    src, dst = possible[int(rng.integers(0, len(possible)))]
    genome.connections.append(ConnectionGene(src, dst, float(rng.normal(0.0, 0.7)), True))
    return True


def mutate_add_node(genome: ToyGenome, rng: np.random.Generator) -> bool:
    conns = enabled_connections(genome)
    if not conns:
        return False
    conn = conns[int(rng.integers(0, len(conns)))]
    src_order = genome.nodes[conn.src].order
    dst_order = genome.nodes[conn.dst].order
    if not src_order < dst_order:
        return False
    conn.enabled = False
    node_id = genome.next_node_id
    genome.next_node_id += 1
    genome.nodes[node_id] = NodeGene(
        node_id=node_id,
        order=(src_order + dst_order) / 2.0,
        activation=str(rng.choice(ACTIVATIONS)),
        bias=0.0,
    )
    genome.connections.append(ConnectionGene(conn.src, node_id, 1.0, True))
    genome.connections.append(ConnectionGene(node_id, conn.dst, conn.weight, True))
    return True


def mutate_delete_connection(genome: ToyGenome, rng: np.random.Generator) -> bool:
    conns = enabled_connections(genome)
    if len(conns) <= 1:
        return False
    conn = conns[int(rng.integers(0, len(conns)))]
    conn.enabled = False
    return True


def mutate_activation(genome: ToyGenome, rng: np.random.Generator) -> bool:
    nodes = hidden_nodes(genome)
    if not nodes:
        return False
    node = nodes[int(rng.integers(0, len(nodes)))]
    choices = [a for a in ACTIVATIONS if a != node.activation]
    node.activation = str(rng.choice(choices))
    return True


def mutate_weights(genome: ToyGenome, rng: np.random.Generator) -> None:
    for conn in enabled_connections(genome):
        if rng.random() < 0.25:
            conn.weight += float(rng.normal(0.0, 0.3))
    for node in genome.nodes.values():
        if node.node_id not in (0, 1) and rng.random() < 0.25:
            node.bias += float(rng.normal(0.0, 0.2))


def mutate(genome: ToyGenome, rng: np.random.Generator) -> ToyGenome:
    child = copy.deepcopy(genome)
    if rng.random() < 0.45:
        mutate_add_connection(child, rng)
    if rng.random() < 0.28:
        mutate_add_node(child, rng)
    if rng.random() < 0.18:
        mutate_activation(child, rng)
    if rng.random() < 0.05:
        mutate_delete_connection(child, rng)
    mutate_weights(child, rng)
    return child


def dataset_circle(rng: np.random.Generator, n: int) -> Tuple[np.ndarray, np.ndarray]:
    x = rng.uniform(-1.0, 1.0, size=(n, 2)).astype(np.float32)
    r = np.sqrt(np.sum(x * x, axis=1))
    y = (r < 0.55).astype(np.float32)
    return x, y


def dataset_xor(rng: np.random.Generator, n: int) -> Tuple[np.ndarray, np.ndarray]:
    x = rng.uniform(-1.0, 1.0, size=(n, 2)).astype(np.float32)
    y = ((x[:, 0] * x[:, 1]) > 0.0).astype(np.float32)
    return x, y


def dataset_spiral(rng: np.random.Generator, n: int) -> Tuple[np.ndarray, np.ndarray]:
    half = n // 2
    r = np.linspace(0.05, 1.0, half, dtype=np.float32)
    theta = 1.75 * math.pi * r
    x0 = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
    x1 = np.stack([r * np.cos(theta + math.pi), r * np.sin(theta + math.pi)], axis=1)
    x = np.concatenate([x0, x1], axis=0)
    y = np.concatenate([np.zeros(half), np.ones(half)], axis=0).astype(np.float32)
    x += rng.normal(0.0, 0.08, size=x.shape).astype(np.float32)
    idx = rng.permutation(len(x))
    return x[idx].astype(np.float32), y[idx].astype(np.float32)


DATASETS = {
    "circle": dataset_circle,
    "xor": dataset_xor,
    "spiral": dataset_spiral,
}


def split_data(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, train_frac: float = 0.8):
    idx = rng.permutation(len(x))
    n_train = int(round(len(x) * train_frac))
    train_idx = idx[:n_train]
    val_idx = idx[n_train:]
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def activation_counts(genome: ToyGenome) -> Dict[str, int]:
    counts = {name: 0 for name in ACTIVATIONS}
    for node in hidden_nodes(genome):
        counts[node.activation] = counts.get(node.activation, 0) + 1
    return counts


def genome_summary(genome: ToyGenome) -> Dict[str, object]:
    return {
        "nodes": len(genome.nodes),
        "hidden_nodes": len(hidden_nodes(genome)),
        "enabled_connections": len(enabled_connections(genome)),
        "total_connections": len(genome.connections),
        "activation_counts": activation_counts(genome),
    }


def save_genome(path: Path, genome: ToyGenome) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(genome, f)


def load_genome(path: Path) -> ToyGenome:
    with path.open("rb") as f:
        return pickle.load(f)


def append_csv(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def evolve_task(
    task: str,
    out_dir: Path,
    *,
    seed: int = 0,
    population_size: int = 32,
    generations: int = 12,
    samples: int = 600,
    train_steps: int = 220,
    lr: float = 0.03,
    complexity_penalty: float = 0.003,
) -> ToyGenome:
    rng = np.random.default_rng(seed)
    x, y = DATASETS[task](rng, samples)
    x_train, y_train, x_val, y_val = split_data(x, y, rng)
    population = [make_minimal_genome(rng) for _ in range(population_size)]
    history_path = out_dir / "history.csv"
    best: Optional[ToyGenome] = None

    for generation in range(generations):
        evaluated = []
        for genome in population:
            metrics = train_weights(genome, x_train, y_train, x_val, y_val, steps=train_steps, lr=lr, l2=1e-4)
            summary = genome_summary(genome)
            complexity = summary["hidden_nodes"] + 0.5 * summary["enabled_connections"]
            genome.fitness = metrics["val_acc"] - 0.25 * metrics["val_loss"] - complexity_penalty * complexity
            genome.metrics = metrics
            evaluated.append(genome)
        evaluated.sort(key=lambda g: g.fitness, reverse=True)
        if best is None or evaluated[0].fitness > best.fitness:
            best = copy.deepcopy(evaluated[0])
            save_genome(out_dir / "best_genome.pkl", best)
        row = {
            "generation": generation,
            "best_fitness": evaluated[0].fitness,
            "best_val_acc": evaluated[0].metrics["val_acc"],
            "best_val_loss": evaluated[0].metrics["val_loss"],
            "mean_fitness": float(np.mean([g.fitness for g in evaluated])),
            **genome_summary(evaluated[0]),
        }
        row["activation_counts"] = str(row["activation_counts"])
        append_csv(history_path, row)

        elites = evaluated[: max(2, population_size // 5)]
        next_population = [copy.deepcopy(g) for g in elites]
        while len(next_population) < population_size:
            parent = elites[int(rng.integers(0, len(elites)))]
            next_population.append(mutate(parent, rng))
        population = next_population

    assert best is not None
    # Re-evaluate and persist final metrics on the original split.
    best.metrics = train_weights(best, x_train, y_train, x_val, y_val, steps=train_steps, lr=lr, l2=1e-4)
    save_genome(out_dir / "best_genome.pkl", best)
    payload = {
        "task": task,
        "seed": seed,
        "population_size": population_size,
        "generations": generations,
        "samples": samples,
        "train_steps": train_steps,
        "lr": lr,
        "complexity_penalty": complexity_penalty,
        "metrics": best.metrics,
        "genome": genome_summary(best),
        "no_recurrent_connections": True,
        "weights_trained_with": "JAX backpropagation / Adam",
        "architecture_evolved_with": "NEAT-like mutation and selection",
    }
    write_json(out_dir / "summary.json", payload)
    np.savez(out_dir / "dataset.npz", x=x, y=y)
    return best


def plot_decision_boundary(genome: ToyGenome, dataset_path: Path, output: Path) -> None:
    data = np.load(dataset_path)
    x = data["x"]
    y = data["y"]
    grid = np.linspace(-1.25, 1.25, 220, dtype=np.float32)
    xx, yy = np.meshgrid(grid, grid)
    xy = np.stack([xx.ravel(), yy.ravel()], axis=1)
    params = jnp.asarray(pack_params(genome), dtype=jnp.float32)
    probs = np.asarray(jax.nn.sigmoid(forward_logits(genome, params, jnp.asarray(xy, dtype=jnp.float32)))).reshape(xx.shape)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, probs, levels=np.linspace(0.0, 1.0, 21), cmap="RdBu_r", alpha=0.75)
    plt.contour(xx, yy, probs, levels=[0.5], colors="black", linewidths=1.5)
    plt.scatter(x[:, 0], x[:, 1], c=y, cmap="coolwarm", s=14, edgecolors="white", linewidths=0.25)
    plt.xlim(-1.25, 1.25)
    plt.ylim(-1.25, 1.25)
    plt.title("Backprop NEAT decision boundary")
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def plot_network(genome: ToyGenome, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    layers: Dict[float, List[int]] = {}
    for node_id, node in genome.nodes.items():
        layers.setdefault(round(node.order, 4), []).append(node_id)
    pos = {}
    for order, node_ids in sorted(layers.items()):
        node_ids = sorted(node_ids)
        for i, node_id in enumerate(node_ids):
            y = 0.5 if len(node_ids) == 1 else 1.0 - i / (len(node_ids) - 1)
            pos[node_id] = (order, y)

    colors = {
        "input": "#4c78a8",
        "identity": "#888888",
        "tanh": "#f58518",
        "sigmoid": "#54a24b",
        "relu": "#e45756",
        "elu": "#b279a2",
    }
    plt.figure(figsize=(8, 5))
    for conn in enabled_connections(genome):
        x0, y0 = pos[conn.src]
        x1, y1 = pos[conn.dst]
        color = "#3565a3" if conn.weight >= 0 else "#b64242"
        width = 0.6 + min(3.5, abs(conn.weight))
        plt.plot([x0, x1], [y0, y1], color=color, alpha=0.35, linewidth=width)
    for node_id, node in genome.nodes.items():
        x, y = pos[node_id]
        label = "x" if node_id == 0 else "y" if node_id == 1 else "out" if node_id == 2 else f"{node_id}\n{node.activation}"
        plt.scatter([x], [y], s=700 if node_id in (0, 1, 2) else 520, color=colors.get(node.activation, "#999999"), edgecolors="black", linewidths=0.8, zorder=3)
        plt.text(x, y, label, ha="center", va="center", fontsize=8, color="white", zorder=4)
    plt.axis("off")
    plt.title("Evolved feed-forward architecture")
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def plot_history(history_path: Path, output: Path) -> None:
    rows = []
    with history_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        return
    gen = [int(r["generation"]) for r in rows]
    acc = [float(r["best_val_acc"]) for r in rows]
    hidden = [int(r["hidden_nodes"]) for r in rows]
    conns = [int(r["enabled_connections"]) for r in rows]
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].plot(gen, acc, color="#2f6f9f")
    axes[0].set_title("Validation accuracy")
    axes[0].set_xlabel("Generation")
    axes[0].set_ylim(0.0, 1.02)
    axes[1].plot(gen, hidden, label="hidden nodes", color="#7a4aa0")
    axes[1].plot(gen, conns, label="enabled connections", color="#d18f00")
    axes[1].set_title("Architecture complexity")
    axes[1].set_xlabel("Generation")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
