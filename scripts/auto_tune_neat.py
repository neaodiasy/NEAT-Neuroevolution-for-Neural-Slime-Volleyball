#!/usr/bin/env python
"""Automatic experiment manager for SlimeVolley NEAT tuning."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/Users/zhongxin/sakana-task1/.venv/bin/python")
RUNS = ROOT / "outputs" / "runs"
EVALS = ROOT / "outputs" / "evals"
AUTO = ROOT / "outputs" / "auto_tune"


SUMMARY_FIELDS = [
    "round",
    "run_name",
    "route",
    "generations",
    "pop_size",
    "episodes",
    "top_k",
    "robust_episodes",
    "curriculum_power",
    "robust_mix_start",
    "robust_mix_end",
    "internal_score_weight",
    "best_eval_mean",
    "best_eval_draw_win",
    "seed_audit_mean",
    "seed_audit_draw_win",
    "level_0_mean",
    "level_025_mean",
    "level_05_mean",
    "level_075_mean",
    "full_internal_mean",
    "nodes",
    "enabled_connections",
    "species_count",
    "activation_counts",
    "diagnosis",
    "next_action",
]


@dataclass
class Budget:
    generations: int
    pop_size: int
    episodes: int
    top_k: int
    robust_episodes: int
    final_eval_episodes: int
    audit_seed_end: int
    level_episodes: int


BUDGETS = {
    "small": Budget(6, 80, 1, 4, 4, 40, 49, 10),
    "sprint": Budget(28, 160, 1, 8, 8, 20, 39, 6),
    "medium": Budget(60, 200, 2, 12, 12, 100, 199, 30),
    "large": Budget(160, 300, 3, 16, 16, 100, 999, 50),
}


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def tail_text(path: Path, lines: int = 8) -> str:
    if not path.exists() or lines <= 0:
        return ""
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except Exception:
        return ""


def run_cmd(cmd: List[str], cwd: Path, log_path: Path, timeout: Optional[float], heartbeat: int = 30, tail_lines: int = 8) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        start = time.time()
        last_beat = start
        try:
            while True:
                code = proc.poll()
                if code is not None:
                    return int(code)
                now = time.time()
                if timeout is not None and now - start > timeout:
                    log.write("\nTIMEOUT: command exceeded remaining wall-clock budget.\n")
                    log.flush()
                    os.killpg(proc.pid, signal.SIGTERM)
                    return 124
                if heartbeat > 0 and now - last_beat >= heartbeat:
                    print(f"[auto_tune] still running: {log_path}")
                    recent = tail_text(log_path, tail_lines)
                    if recent:
                        print(recent)
                    last_beat = now
                time.sleep(1.0)
        except KeyboardInterrupt:
            log.write("\nINTERRUPTED: received KeyboardInterrupt, terminating child process group.\n")
            log.flush()
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            raise


def append_summary(summary_path: Path, row: Dict[str, object]) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    exists = summary_path.exists()
    with summary_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in SUMMARY_FIELDS})


def load_existing_rounds(summary_path: Path) -> int:
    if not summary_path.exists():
        return 0
    with summary_path.open(newline="", encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


def archive_incomplete_round(session_dir: Path, round_idx: int) -> None:
    round_dir = session_dir / f"round_{round_idx:03d}"
    if not round_dir.exists() or (round_dir / "diagnosis.md").exists():
        return
    stamp = time.strftime("%Y%m%d_%H%M%S")
    command = read_json(round_dir / "command.json", {})
    run_name = None
    train = command.get("train") if isinstance(command, dict) else None
    if isinstance(train, list) and "--run-name" in train:
        idx = train.index("--run-name")
        if idx + 1 < len(train):
            run_name = str(train[idx + 1])
    archived_round = session_dir / f"round_{round_idx:03d}_interrupted_{stamp}"
    round_dir.rename(archived_round)
    if run_name:
        run_dir = RUNS / run_name
        if run_dir.exists() and not (run_dir / "best_genome.pkl").exists():
            run_dir.rename(RUNS / f"{run_name}_interrupted_{stamp}")
    print(f"[auto_tune] archived incomplete round to {archived_round}")


def latest_history(run_dir: Path) -> Dict[str, str]:
    history = run_dir / "history.csv"
    if not history.exists():
        return {}
    with history.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else {}


def strategy_by_name(name: str, budget: Budget) -> Dict[str, object]:
    """Explicit strategy override for faster experimental sprints."""
    if name == "scripted_drill_sprint_v1":
        return {
            "tag": "scripted_drill_sprint_v1",
            "route": "scripted_drill_v3",
            "generations": max(budget.generations, 32),
            "pop_size": max(budget.pop_size, 180),
            "episodes": 2,
            "top_k": max(budget.top_k, 12),
            "robust_episodes": max(budget.robust_episodes, 12),
            "curriculum_power": 0.85,
            "robust_mix_start": 0.50,
            "robust_mix_end": 0.93,
            "internal_score_weight": 18.0,
            "extra": [
                "--interleaved-curriculum",
                "--curriculum-levels",
                "0.0,0.25,0.50,0.75,1.0",
                "--curriculum-weights-start",
                "0.35,0.25,0.20,0.12,0.08",
                "--curriculum-weights-end",
                "0.08,0.12,0.20,0.25,0.35",
                "--score-weight",
                "8.0",
                "--return-weight",
                "45.0",
                "--return-event-weight",
                "38.0",
                "--clear-weight",
                "95.0",
                "--clear-depth-weight",
                "70.0",
                "--approach-weight",
                "35.0",
                "--danger-penalty",
                "16.0",
                "--away-speed-weight",
                "26.0",
                "--contact-weight",
                "36.0",
                "--min-dist-weight",
                "28.0",
                "--entropy-weight",
                "2.0",
                "--drill-steps",
                "480",
            ],
        }
    if name == "scripted_mix_sprint_v1":
        return {
            "tag": "scripted_mix_sprint_v1",
            "route": "scripted_mix_v4",
            "generations": max(budget.generations, 36),
            "pop_size": max(budget.pop_size, 200),
            "episodes": 1,
            "top_k": max(budget.top_k, 12),
            "robust_episodes": max(budget.robust_episodes, 12),
            "curriculum_power": 0.8,
            "robust_mix_start": 0.58,
            "robust_mix_end": 0.96,
            "internal_score_weight": 24.0,
            "extra": [
                "--interleaved-curriculum",
                "--curriculum-levels",
                "0.0,0.25,0.50,0.75,1.0",
                "--curriculum-weights-start",
                "0.28,0.24,0.20,0.16,0.12",
                "--curriculum-weights-end",
                "0.06,0.09,0.15,0.25,0.45",
                "--internal-quick-weight",
                "0.45",
                "--score-weight",
                "12.0",
                "--return-weight",
                "40.0",
                "--return-event-weight",
                "32.0",
                "--clear-weight",
                "75.0",
                "--clear-depth-weight",
                "55.0",
                "--approach-weight",
                "30.0",
                "--danger-penalty",
                "18.0",
                "--away-speed-weight",
                "22.0",
                "--contact-weight",
                "34.0",
                "--min-dist-weight",
                "26.0",
                "--entropy-weight",
                "2.0",
                "--drill-steps",
                "420",
            ],
        }
    if name == "return_event_sprint_v1":
        return {
            "tag": "return_event_sprint_v1",
            "route": "curriculum_v2",
            "generations": budget.generations,
            "pop_size": max(budget.pop_size, 160),
            "episodes": 1,
            "top_k": max(budget.top_k, 8),
            "robust_episodes": max(budget.robust_episodes, 8),
            "curriculum_power": 0.9,
            "robust_mix_start": 0.55,
            "robust_mix_end": 0.95,
            "internal_score_weight": 18.0,
            "extra": [
                "--interleaved-curriculum",
                "--curriculum-levels",
                "0.0,0.25,0.50,0.75,0.95",
                "--curriculum-weights-start",
                "0.10,0.15,0.25,0.25,0.25",
                "--curriculum-weights-end",
                "0.03,0.07,0.15,0.25,0.50",
                "--return-weight",
                "55.0",
                "--return-event-weight",
                "24.0",
                "--clear-weight",
                "60.0",
                "--approach-weight",
                "32.0",
                "--danger-penalty",
                "24.0",
                "--away-speed-weight",
                "26.0",
                "--contact-weight",
                "42.0",
                "--min-dist-weight",
                "32.0",
                "--entropy-weight",
                "2.5",
            ],
        }
    if name == "return_event_robust_v3":
        previous = {"diagnosis": "transfer_gap weak_progress", "full_internal_mean": -4.86, "level_05_mean": -1.7, "species_count": 8, "nodes": 20}
        return strategy_for(2, previous, budget)
    if name == "novelty_sprint_v1":
        return {
            "tag": "novelty_sprint_v1",
            "route": "novelty_selfplay_v2",
            "generations": budget.generations,
            "pop_size": max(budget.pop_size, 160),
            "episodes": 1,
            "top_k": max(budget.top_k, 8),
            "robust_episodes": max(budget.robust_episodes, 8),
            "curriculum_power": 1.0,
            "robust_mix_start": 0.50,
            "robust_mix_end": 0.90,
            "internal_score_weight": 16.0,
            "extra": ["--archive-size", "32"],
        }
    raise ValueError(f"Unknown strategy override: {name}")


def strategy_for(round_idx: int, previous: Optional[Dict[str, object]], budget: Budget) -> Dict[str, object]:
    """Choose the next experiment based on the previous failure mode."""
    if round_idx == 0 or previous is None:
        name = "curriculum_v2_slow_ramp"
        return {
            "tag": name,
            "route": "curriculum_v2",
            "generations": budget.generations,
            "pop_size": budget.pop_size,
            "episodes": budget.episodes,
            "top_k": budget.top_k,
            "robust_episodes": budget.robust_episodes,
            "curriculum_power": 2.2,
            "robust_mix_start": 0.25,
            "robust_mix_end": 0.80,
            "internal_score_weight": 10.0,
            "extra": [],
        }

    diagnosis = str(previous.get("diagnosis", ""))
    full_mean = float(previous.get("full_internal_mean", previous.get("best_eval_mean", -5.0)) or -5.0)
    level05 = float(previous.get("level_05_mean", -5.0) or -5.0)
    species = int(float(previous.get("species_count", 0) or 0))
    nodes = int(float(previous.get("nodes", 0) or 0))

    if "transfer_gap" in diagnosis or (level05 > -2.5 and full_mean <= -4.7):
        transfer_cycle = (round_idx - 1) % 7
        if transfer_cycle == 0:
            return strategy_by_name("scripted_mix_sprint_v1", budget)
        if transfer_cycle == 1:
            return {
                "tag": "interleaved_curriculum_v1",
                "route": "curriculum_v2",
                "generations": budget.generations,
                "pop_size": budget.pop_size,
                "episodes": max(1, budget.episodes),
                "top_k": budget.top_k,
                "robust_episodes": budget.robust_episodes,
                "curriculum_power": 1.0,
                "robust_mix_start": 0.35,
                "robust_mix_end": 0.85,
                "internal_score_weight": 12.0,
                "extra": [
                    "--interleaved-curriculum",
                    "--curriculum-levels",
                    "0.0,0.35,0.65,0.9",
                    "--curriculum-weights-start",
                    "0.25,0.30,0.25,0.20",
                    "--curriculum-weights-end",
                    "0.10,0.20,0.30,0.40",
                ],
            }
        if transfer_cycle == 2:
            return {
                "tag": "return_event_robust_v3",
                "route": "curriculum_v2",
                "generations": budget.generations,
                "pop_size": max(budget.pop_size, 240),
                "episodes": budget.episodes,
                "top_k": max(budget.top_k, 20),
                "robust_episodes": max(budget.robust_episodes, 20),
                "curriculum_power": 1.0,
                "robust_mix_start": 0.45,
                "robust_mix_end": 0.92,
                "internal_score_weight": 16.0,
                "extra": [
                    "--interleaved-curriculum",
                    "--curriculum-levels",
                    "0.0,0.25,0.50,0.75,0.95",
                    "--curriculum-weights-start",
                    "0.15,0.20,0.25,0.20,0.20",
                    "--curriculum-weights-end",
                    "0.05,0.10,0.20,0.25,0.40",
                    "--return-weight",
                    "60.0",
                    "--return-event-weight",
                    "22.0",
                    "--clear-weight",
                    "55.0",
                    "--approach-weight",
                    "30.0",
                    "--danger-penalty",
                    "22.0",
                    "--away-speed-weight",
                    "24.0",
                    "--contact-weight",
                    "45.0",
                    "--min-dist-weight",
                    "35.0",
                    "--entropy-weight",
                    "3.0",
                ],
            }
        if transfer_cycle == 3:
            return {
                "tag": "stronger_full_probe_v1",
                "route": "curriculum_v2",
                "generations": budget.generations,
                "pop_size": budget.pop_size,
                "episodes": budget.episodes,
                "top_k": max(budget.top_k, 16),
                "robust_episodes": max(budget.robust_episodes, 16),
                "curriculum_power": 1.4,
                "robust_mix_start": 0.45,
                "robust_mix_end": 0.90,
                "internal_score_weight": 15.0,
                "extra": ["--interleaved-curriculum"],
            }
        if transfer_cycle == 4:
            return {
                "tag": "return_event_v2",
                "route": "curriculum_v2",
                "generations": budget.generations,
                "pop_size": budget.pop_size,
                "episodes": max(budget.episodes, 2),
                "top_k": max(budget.top_k, 16),
                "robust_episodes": max(budget.robust_episodes, 16),
                "curriculum_power": 1.0,
                "robust_mix_start": 0.40,
                "robust_mix_end": 0.88,
                "internal_score_weight": 14.0,
                "extra": [
                    "--interleaved-curriculum",
                    "--curriculum-levels",
                    "0.0,0.25,0.50,0.75,0.95",
                    "--curriculum-weights-start",
                    "0.18,0.22,0.25,0.20,0.15",
                    "--curriculum-weights-end",
                    "0.08,0.12,0.20,0.25,0.35",
                    "--return-weight",
                    "60.0",
                    "--return-event-weight",
                    "18.0",
                    "--clear-weight",
                    "45.0",
                    "--approach-weight",
                    "25.0",
                    "--danger-penalty",
                    "18.0",
                    "--away-speed-weight",
                    "20.0",
                    "--contact-weight",
                    "45.0",
                    "--min-dist-weight",
                    "30.0",
                    "--entropy-weight",
                    "3.0",
                ],
            }
        if transfer_cycle == 5:
            return {
                "tag": "novelty_curriculum_v1",
                "route": "novelty_selfplay_v2",
                "generations": budget.generations,
                "pop_size": budget.pop_size,
                "episodes": budget.episodes,
                "top_k": budget.top_k,
                "robust_episodes": budget.robust_episodes,
                "curriculum_power": 1.0,
                "robust_mix_start": 0.45,
                "robust_mix_end": 0.80,
                "internal_score_weight": 12.0,
                "extra": ["--archive-size", "24"],
            }
        if transfer_cycle == 6:
            return {
                "tag": "larger_population_v1",
                "route": "curriculum_v2",
                "generations": budget.generations,
                "pop_size": int(math.ceil(budget.pop_size * 1.5)),
                "episodes": budget.episodes,
                "top_k": max(budget.top_k, 16),
                "robust_episodes": budget.robust_episodes,
                "curriculum_power": 1.6,
                "robust_mix_start": 0.35,
                "robust_mix_end": 0.85,
                "internal_score_weight": 12.0,
                "extra": ["--interleaved-curriculum"],
            }
        return {
            "tag": "speciation_adjusted_v1",
            "route": "curriculum_v2",
            "generations": budget.generations,
            "pop_size": max(budget.pop_size, 220),
            "episodes": budget.episodes,
            "top_k": budget.top_k,
            "robust_episodes": budget.robust_episodes,
            "curriculum_power": 1.8,
            "robust_mix_start": 0.30,
            "robust_mix_end": 0.80,
            "internal_score_weight": 11.0,
            "extra": ["--interleaved-curriculum"],
        }

    if full_mean <= -4.8 and "weak_progress" not in diagnosis:
        return {
            "tag": "novelty_curriculum_v1",
            "route": "novelty_selfplay_v2",
            "generations": budget.generations,
            "pop_size": budget.pop_size,
            "episodes": budget.episodes,
            "top_k": budget.top_k,
            "robust_episodes": budget.robust_episodes,
            "curriculum_power": 1.0,
            "robust_mix_start": 0.45,
            "robust_mix_end": 0.75,
            "internal_score_weight": 12.0,
            "extra": ["--archive-size", "24"],
        }

    if nodes < 8 or species <= 1:
        return {
            "tag": "speciation_adjusted_v1",
            "route": "curriculum_v2",
            "generations": budget.generations,
            "pop_size": max(budget.pop_size, 220),
            "episodes": budget.episodes,
            "top_k": budget.top_k,
            "robust_episodes": budget.robust_episodes,
            "curriculum_power": 1.8,
            "robust_mix_start": 0.30,
            "robust_mix_end": 0.80,
            "internal_score_weight": 11.0,
            "extra": ["--interleaved-curriculum"],
        }

    return {
        "tag": "stronger_full_probe_v1",
        "route": "curriculum_v2",
        "generations": budget.generations,
        "pop_size": budget.pop_size,
        "episodes": budget.episodes,
        "top_k": max(budget.top_k, 16),
        "robust_episodes": max(budget.robust_episodes, 16),
        "curriculum_power": 1.5,
        "robust_mix_start": 0.45,
        "robust_mix_end": 0.90,
        "internal_score_weight": 15.0,
        "extra": ["--interleaved-curriculum"],
    }


def make_train_cmd(plan: Dict[str, object], run_name: str, workers: int, seed: int, final_eval_episodes: int) -> List[str]:
    cmd = [
        str(PYTHON),
        "scripts/train_v2_neat.py",
        "--route",
        str(plan["route"]),
        "--generations",
        str(plan["generations"]),
        "--pop-size",
        str(plan["pop_size"]),
        "--workers",
        str(workers),
        "--episodes",
        str(plan["episodes"]),
        "--top-k",
        str(plan["top_k"]),
        "--robust-episodes",
        str(plan["robust_episodes"]),
        "--curriculum-power",
        str(plan["curriculum_power"]),
        "--robust-mix-start",
        str(plan["robust_mix_start"]),
        "--robust-mix-end",
        str(plan["robust_mix_end"]),
        "--internal-score-weight",
        str(plan["internal_score_weight"]),
        "--seed",
        str(seed),
        "--run-name",
        run_name,
        "--final-eval-episodes",
        str(final_eval_episodes),
    ]
    cmd.extend([str(x) for x in plan.get("extra", [])])
    return cmd


def run_evaluations(
    run_dir: Path,
    round_dir: Path,
    budget: Budget,
    timeout: Optional[float],
    eval_mode: str = "full",
    quick_eval_episodes: int = 30,
    quick_audit_seeds: int = 40,
    quick_level_episodes: int = 6,
    confirm_threshold: float = -4.65,
) -> Dict[str, object]:
    genome = run_dir / "best_genome.pkl"

    def eval_once(label: str, episodes: int, audit_seed_end: int, level_episodes: int) -> Dict[str, object]:
        eval_path = round_dir / f"eval_full_{label}.json"
        audit_prefix = round_dir / f"seed_audit_0_{audit_seed_end}_{label}"
        levels_prefix = round_dir / f"curriculum_levels_{label}"

        run_cmd(
            [
                str(PYTHON),
                "scripts/evaluate_policy.py",
                "--genome",
                str(genome),
                "--episodes",
                str(episodes),
                "--seed-start",
                "0",
                "--output",
                str(eval_path),
            ],
            ROOT,
            round_dir / f"eval_full_{label}.log",
            timeout,
            0,
            0,
        )
        run_cmd(
            [
                str(PYTHON),
                "scripts/seed_audit.py",
                "--genome",
                str(genome),
                "--seed-start",
                "0",
                "--seed-end",
                str(audit_seed_end),
                "--output-prefix",
                str(audit_prefix),
            ],
            ROOT,
            round_dir / f"seed_audit_{label}.log",
            timeout,
            0,
            0,
        )
        run_cmd(
            [
                str(PYTHON),
                "scripts/evaluate_curriculum_levels.py",
                "--genome",
                str(genome),
                "--episodes",
                str(level_episodes),
                "--seed-start",
                "0",
                "--output-prefix",
                str(levels_prefix),
            ],
            ROOT,
            round_dir / f"curriculum_levels_{label}.log",
            timeout,
            0,
            0,
        )
        return {
            "eval100": read_json(eval_path, {}),
            "audit": read_json(audit_prefix.with_suffix(".json"), {}),
            "levels": read_json(levels_prefix.with_suffix(".json"), {}),
            "label": label,
        }

    if eval_mode == "full":
        return eval_once("100", 100, budget.audit_seed_end, budget.level_episodes)

    quick_end = max(0, int(quick_audit_seeds) - 1)
    quick = eval_once("quick", int(quick_eval_episodes), quick_end, int(quick_level_episodes))
    eval_mean = float((quick.get("eval100") or {}).get("mean_score", -5.0))
    draw_win = float((quick.get("eval100") or {}).get("draw_win_rate", 0.0))
    if eval_mode == "auto" and (eval_mean >= confirm_threshold or draw_win > 0.0):
        confirmed = eval_once("100", 100, budget.audit_seed_end, budget.level_episodes)
        write_json(round_dir / "quick_eval_preconfirm.json", quick)
        return confirmed

    return quick


def diagnose(plan: Dict[str, object], run_dir: Path, evals: Dict[str, object]) -> Dict[str, object]:
    eval100 = evals.get("eval100") or {}
    audit = evals.get("audit") or {}
    levels = evals.get("levels") or {}
    history = latest_history(run_dir)

    full_mean = float((levels.get("full_internal") or eval100).get("mean_score", eval100.get("mean_score", -5.0)))
    eval_mean = float(eval100.get("mean_score", -5.0))
    audit_mean = float(audit.get("mean_score", -5.0))
    level0 = float((levels.get("curriculum_0.00") or {}).get("mean_score", -5.0))
    level025 = float((levels.get("curriculum_0.25") or {}).get("mean_score", -5.0))
    level05 = float((levels.get("curriculum_0.50") or {}).get("mean_score", -5.0))
    level075 = float((levels.get("curriculum_0.75") or {}).get("mean_score", -5.0))
    entropy = float(history.get("best_action_entropy", 0.0) or 0.0)
    species = int(float(history.get("species_count", 0) or 0))
    nodes = int(float(eval100.get("nodes", 0) or 0))
    conns = int(float(eval100.get("enabled_connections", 0) or 0))

    tags = []
    notes = []
    if eval_mean <= -4.8 and full_mean <= -4.8:
        tags.append("full_internal_flat")
        notes.append("Full internal remains near all-loss behavior.")
    if max(level0, level025, level05) > -2.5 and full_mean <= -4.7:
        tags.append("transfer_gap")
        tags.append("weak_progress")
        notes.append("Weak/medium curriculum improves but full internal transfer is poor.")
    if level05 > -2.5:
        tags.append("weak_progress")
    if nodes < 8 or conns < 20:
        tags.append("topology_small")
        notes.append("Champion topology is still small.")
    if species <= 1:
        tags.append("species_collapsed")
        notes.append("Species count is too low.")
    if species > 30:
        tags.append("species_too_many")
        notes.append("Species count is high and may fragment selection.")
    if entropy < 0.08:
        tags.append("constant_action_risk")
        notes.append("Action entropy is very low.")
    if eval_mean - audit_mean > 1.0:
        tags.append("lucky_seed_overfit")
        notes.append("Eval score is much better than seed audit.")
    if not tags:
        tags.append("continue_scale")
        notes.append("No fatal collapse detected; continue scaling with stronger robust probes.")

    return {
        "tags": tags,
        "notes": notes,
        "eval_mean": eval_mean,
        "audit_mean": audit_mean,
        "full_mean": full_mean,
        "level0": level0,
        "level025": level025,
        "level05": level05,
        "level075": level075,
        "species": species,
        "nodes": nodes,
        "enabled_connections": conns,
        "activation_counts": eval100.get("activation_counts", {}),
        "draw_win": float(eval100.get("draw_win_rate", 0.0) or 0.0),
        "audit_draw_win": float(audit.get("draw_win_rate", 0.0) or 0.0),
    }


def write_round_docs(round_dir: Path, plan: Dict[str, object], run_name: str, diagnosis: Dict[str, object], next_plan: Dict[str, object]) -> None:
    diag = [
        f"# Round Diagnosis: {run_name}",
        "",
        f"- Route: `{plan['route']}`",
        f"- Tags: `{', '.join(diagnosis['tags'])}`",
        f"- Eval mean: `{diagnosis['eval_mean']}`",
        f"- Seed audit mean: `{diagnosis['audit_mean']}`",
        f"- Full internal mean: `{diagnosis['full_mean']}`",
        f"- Curriculum means: level0 `{diagnosis['level0']}`, level025 `{diagnosis['level025']}`, level05 `{diagnosis['level05']}`, level075 `{diagnosis['level075']}`",
        f"- Nodes/connections: `{diagnosis['nodes']}` / `{diagnosis['enabled_connections']}`",
        f"- Species count: `{diagnosis['species']}`",
        f"- Activation counts: `{diagnosis['activation_counts']}`",
        "",
        "## Notes",
        "",
    ]
    diag.extend(f"- {note}" for note in diagnosis["notes"])
    (round_dir / "diagnosis.md").write_text("\n".join(diag) + "\n", encoding="utf-8")

    next_text = [
        "# Next Plan",
        "",
        f"- Next action: `{next_plan['tag']}`",
        f"- Route: `{next_plan['route']}`",
        f"- Generations: `{next_plan['generations']}`",
        f"- Population: `{next_plan['pop_size']}`",
        f"- Top-k / robust episodes: `{next_plan['top_k']}` / `{next_plan['robust_episodes']}`",
        f"- Curriculum power: `{next_plan['curriculum_power']}`",
        f"- Robust mix: `{next_plan['robust_mix_start']}` -> `{next_plan['robust_mix_end']}`",
        f"- Internal score weight: `{next_plan['internal_score_weight']}`",
        f"- Extra args: `{' '.join(str(x) for x in next_plan.get('extra', []))}`",
    ]
    (round_dir / "next_plan.md").write_text("\n".join(next_text) + "\n", encoding="utf-8")


def copy_artifacts(run_dir: Path, round_dir: Path) -> None:
    for name in ["command.json", "config_template.cfg", "resolved_neat.cfg", "history.csv", "best_genome.pkl", "best_champion_probe.json", "final_eval_20.json", "final_eval_40.json", "final_eval_100.json"]:
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, round_dir / name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--session-name", default=None)
    p.add_argument("--max-rounds", type=int, default=8)
    p.add_argument("--max-hours", type=float, default=12.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--base-seed", type=int, default=3000)
    p.add_argument("--start-run", default=None)
    p.add_argument("--budget-mode", choices=sorted(BUDGETS), default="medium")
    p.add_argument("--target", default="mean_score")
    p.add_argument(
        "--force-strategy",
        choices=[
            "scripted_drill_sprint_v1",
            "scripted_mix_sprint_v1",
            "return_event_sprint_v1",
            "return_event_robust_v3",
            "novelty_sprint_v1",
        ],
        default=None,
    )
    p.add_argument("--eval-mode", choices=["full", "quick", "auto"], default="full")
    p.add_argument("--quick-eval-episodes", type=int, default=30)
    p.add_argument("--quick-audit-seeds", type=int, default=40)
    p.add_argument("--quick-level-episodes", type=int, default=6)
    p.add_argument("--confirm-threshold", type=float, default=-4.65)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--heartbeat", type=int, default=30)
    p.add_argument("--tail-lines", type=int, default=8)
    args = p.parse_args()

    session_name = args.session_name or f"auto_{time.strftime('%Y%m%d_%H%M%S')}"
    session_dir = AUTO / session_name
    summary_path = session_dir / "summary.csv"
    state_path = session_dir / "state.json"
    session_dir.mkdir(parents=True, exist_ok=True)
    budget = BUDGETS[args.budget_mode]
    write_json(session_dir / "session_config.json", {**vars(args), "budget": asdict(budget)})

    start_time = time.time()
    state = read_json(state_path, {"best_mean": -999.0, "no_improvement": 0, "last_summary": None}) if args.resume else {"best_mean": -999.0, "no_improvement": 0, "last_summary": None}
    start_round = load_existing_rounds(summary_path) if args.resume else 0
    if args.resume:
        for marker in ["STOPPED_NO_IMPROVEMENT", "SUCCESS"]:
            marker_path = session_dir / marker
            if marker_path.exists():
                marker_path.unlink()
        archive_incomplete_round(session_dir, start_round)

    previous = state.get("last_summary")
    if args.start_run and previous is None:
        previous = {"run_name": args.start_run, "diagnosis": "transfer_gap weak_progress", "full_internal_mean": -4.9, "level_05_mean": -1.7}

    for round_idx in range(start_round, args.max_rounds):
        elapsed_hours = (time.time() - start_time) / 3600.0
        if elapsed_hours >= args.max_hours:
            break
        round_dir = session_dir / f"round_{round_idx:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        plan = strategy_by_name(args.force_strategy, budget) if args.force_strategy else strategy_for(round_idx, previous, budget)
        run_name = f"{session_name}_r{round_idx:03d}_{plan['tag']}"
        seed = args.base_seed + round_idx * 1000
        train_cmd = make_train_cmd(plan, run_name, args.workers, seed, budget.final_eval_episodes)
        write_json(round_dir / "command.json", {"train": train_cmd, "plan": plan, "seed": seed})
        timeout = max(60.0, args.max_hours * 3600.0 - (time.time() - start_time))
        print(f"[auto_tune] round {round_idx}: running {run_name}")
        print(f"[auto_tune] train log: {round_dir / 'train.log'}")
        try:
            code = run_cmd(train_cmd, ROOT, round_dir / "train.log", timeout, args.heartbeat, args.tail_lines)
        except KeyboardInterrupt:
            (round_dir / "INTERRUPTED").write_text("Interrupted by user. Run with --resume to archive this partial round and continue.\n", encoding="utf-8")
            raise
        run_dir = RUNS / run_name
        if code != 0 or not run_dir.exists():
            failure = {"tags": ["train_failed"], "notes": [f"Training command exited with code {code}."], "eval_mean": -999.0, "audit_mean": -999.0, "full_mean": -999.0, "level0": -999.0, "level025": -999.0, "level05": -999.0, "level075": -999.0, "species": 0, "nodes": 0, "enabled_connections": 0, "activation_counts": {}, "draw_win": 0.0, "audit_draw_win": 0.0}
            next_plan = strategy_by_name(args.force_strategy, budget) if args.force_strategy else strategy_for(round_idx + 1, {"diagnosis": "full_internal_flat"}, budget)
            write_round_docs(round_dir, plan, run_name, failure, next_plan)
            break

        copy_artifacts(run_dir, round_dir)
        evals = run_evaluations(
            run_dir,
            round_dir,
            budget,
            timeout,
            args.eval_mode,
            args.quick_eval_episodes,
            args.quick_audit_seeds,
            args.quick_level_episodes,
            args.confirm_threshold,
        )
        diagnosis = diagnose(plan, run_dir, evals)
        next_plan = strategy_by_name(args.force_strategy, budget) if args.force_strategy else strategy_for(round_idx + 1, {"diagnosis": " ".join(diagnosis["tags"]), **diagnosis}, budget)
        write_round_docs(round_dir, plan, run_name, diagnosis, next_plan)

        row = {
            "round": round_idx,
            "run_name": run_name,
            "route": plan["route"],
            "generations": plan["generations"],
            "pop_size": plan["pop_size"],
            "episodes": plan["episodes"],
            "top_k": plan["top_k"],
            "robust_episodes": plan["robust_episodes"],
            "curriculum_power": plan["curriculum_power"],
            "robust_mix_start": plan["robust_mix_start"],
            "robust_mix_end": plan["robust_mix_end"],
            "internal_score_weight": plan["internal_score_weight"],
            "best_eval_mean": diagnosis["eval_mean"],
            "best_eval_draw_win": diagnosis["draw_win"],
            "seed_audit_mean": diagnosis["audit_mean"],
            "seed_audit_draw_win": diagnosis["audit_draw_win"],
            "level_0_mean": diagnosis["level0"],
            "level_025_mean": diagnosis["level025"],
            "level_05_mean": diagnosis["level05"],
            "level_075_mean": diagnosis["level075"],
            "full_internal_mean": diagnosis["full_mean"],
            "nodes": diagnosis["nodes"],
            "enabled_connections": diagnosis["enabled_connections"],
            "species_count": diagnosis["species"],
            "activation_counts": str(diagnosis["activation_counts"]),
            "diagnosis": " ".join(diagnosis["tags"]),
            "next_action": next_plan["tag"],
        }
        append_summary(summary_path, row)

        improved = diagnosis["eval_mean"] > float(state.get("best_mean", -999.0)) + 0.05
        state["best_mean"] = max(float(state.get("best_mean", -999.0)), diagnosis["eval_mean"])
        state["no_improvement"] = 0 if improved else int(state.get("no_improvement", 0)) + 1
        state["last_summary"] = row
        write_json(state_path, state)

        if diagnosis["eval_mean"] > 0.0 or (budget.audit_seed_end >= 999 and diagnosis["audit_mean"] > 0.0):
            (session_dir / "SUCCESS").write_text(f"Round {round_idx} reached target.\n", encoding="utf-8")
            break
        if state["no_improvement"] >= args.patience:
            (session_dir / "STOPPED_NO_IMPROVEMENT").write_text(f"No improvement for {args.patience} rounds.\n", encoding="utf-8")
            break
        previous = row

    print(f"SESSION_DIR {session_dir}")
    print(f"SUMMARY {summary_path}")


if __name__ == "__main__":
    main()
