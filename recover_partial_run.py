from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt


CONFIG_RE = re.compile(
    r"^(?P<timestamp>[\d\-:, ]+) \| INFO \| GA-ANFIS search "
    r"(?P<config_index>\d+)/(?P<config_total>\d+) config=(?P<config>\{.+\})$"
)
FOLD_RE = re.compile(
    r"^(?P<timestamp>[\d\-:, ]+) \| INFO \| config=(?P<config_index>\d+) fold=(?P<fold_index>\d+)/(?P<fold_total>\d+)$"
)
GEN_RE = re.compile(
    r"^(?P<timestamp>[\d\-:, ]+) \| INFO \| generation=(?P<generation>\d+)"
    r" best_fitness=(?P<best_fitness>[\d.]+)"
    r" active_rules=(?P<active_rules>\d+)"
    r" lambda_t=(?P<lambda_t>[\d.]+)"
    r" diversity=(?P<diversity>[\d.]+)$"
)


def parse_timestamp(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S,%f")


def build_artifacts(run_dir: Path) -> None:
    log_path = run_dir / "train.log"
    if not log_path.exists():
        raise FileNotFoundError(f"Missing log file: {log_path}")

    config_total = None
    fold_total = None
    current_config = None
    current_fold = None
    config_definitions: dict[int, str] = {}
    generations: list[dict] = []
    per_fold_generations: dict[tuple[int, int], list[dict]] = defaultdict(list)
    started_at = None
    last_timestamp = None

    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        config_match = CONFIG_RE.match(raw_line)
        if config_match:
            started_at = started_at or parse_timestamp(config_match.group("timestamp"))
            last_timestamp = parse_timestamp(config_match.group("timestamp"))
            current_config = int(config_match.group("config_index"))
            config_total = int(config_match.group("config_total"))
            config_definitions[current_config] = config_match.group("config")
            continue

        fold_match = FOLD_RE.match(raw_line)
        if fold_match:
            started_at = started_at or parse_timestamp(fold_match.group("timestamp"))
            last_timestamp = parse_timestamp(fold_match.group("timestamp"))
            current_config = int(fold_match.group("config_index"))
            current_fold = int(fold_match.group("fold_index"))
            fold_total = int(fold_match.group("fold_total"))
            continue

        generation_match = GEN_RE.match(raw_line)
        if generation_match and current_config is not None and current_fold is not None:
            timestamp = parse_timestamp(generation_match.group("timestamp"))
            started_at = started_at or timestamp
            last_timestamp = timestamp
            row = {
                "timestamp": timestamp.isoformat(),
                "config_index": current_config,
                "fold_index": current_fold,
                "generation": int(generation_match.group("generation")),
                "best_fitness": float(generation_match.group("best_fitness")),
                "active_rules": int(generation_match.group("active_rules")),
                "lambda_t": float(generation_match.group("lambda_t")),
                "diversity": float(generation_match.group("diversity")),
            }
            generations.append(row)
            per_fold_generations[(current_config, current_fold)].append(row)

    if not generations:
        raise ValueError(f"No generation records found in {log_path}")

    completed_folds = []
    partial_folds = []
    for key, rows in sorted(per_fold_generations.items()):
        highest_generation = max(row["generation"] for row in rows)
        fold_record = {
            "config_index": key[0],
            "fold_index": key[1],
            "config": config_definitions.get(key[0]),
            "highest_generation": highest_generation,
            "final_best_fitness": rows[-1]["best_fitness"],
            "final_active_rules": rows[-1]["active_rules"],
            "final_lambda_t": rows[-1]["lambda_t"],
            "final_diversity": rows[-1]["diversity"],
            "samples_logged": len(rows),
            "status": "completed" if highest_generation >= 80 else "partial",
        }
        if fold_record["status"] == "completed":
            completed_folds.append(fold_record)
        else:
            partial_folds.append(fold_record)

    best_entry = max(generations, key=lambda row: row["best_fitness"])
    total_expected_folds = (config_total or 0) * (fold_total or 0)
    elapsed_seconds = None
    if started_at and last_timestamp:
        elapsed_seconds = (last_timestamp - started_at).total_seconds()

    summary = {
        "run_dir": str(run_dir),
        "status": "interrupted_partial_run",
        "started_at": started_at.isoformat() if started_at else None,
        "last_logged_at": last_timestamp.isoformat() if last_timestamp else None,
        "elapsed_seconds_logged": elapsed_seconds,
        "configurations_started": sorted(config_definitions.keys()),
        "configurations_total_expected": config_total,
        "folds_total_expected": total_expected_folds if total_expected_folds else None,
        "folds_completed": len(completed_folds),
        "folds_partial": len(partial_folds),
        "folds_started": len(per_fold_generations),
        "generation_points_logged": len(generations),
        "best_logged_entry": best_entry,
        "completed_folds": completed_folds,
        "partial_folds": partial_folds,
        "note": (
            "This run did not reach artifact-generation stages such as cv_results.json, "
            "best_model.pkl, ROC plots, or confusion matrices. The recovered outputs below "
            "summarize optimization progress only."
        ),
    }

    (run_dir / "partial_progress_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (run_dir / "partial_generation_trace.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "timestamp",
                "config_index",
                "fold_index",
                "generation",
                "best_fitness",
                "active_rules",
                "lambda_t",
                "diversity",
            ],
        )
        writer.writeheader()
        writer.writerows(generations)

    lines = [
        f"Run: {run_dir.name}",
        "Status: interrupted partial run",
        f"Started: {summary['started_at']}",
        f"Last log: {summary['last_logged_at']}",
        f"Configs started: {', '.join(str(x) for x in summary['configurations_started'])} / {config_total}",
        f"Folds completed: {len(completed_folds)} / {total_expected_folds}",
        f"Folds partial: {len(partial_folds)}",
        f"Generation points logged: {len(generations)}",
        (
            "Best logged point: "
            f"config {best_entry['config_index']}, fold {best_entry['fold_index']}, "
            f"generation {best_entry['generation']}, best_fitness={best_entry['best_fitness']:.6f}, "
            f"active_rules={best_entry['active_rules']}, diversity={best_entry['diversity']:.6f}"
        ),
        "",
        "Completed folds:",
    ]
    lines.extend(
        [
            (
                f"- config {row['config_index']} fold {row['fold_index']}: "
                f"gen {row['highest_generation']}, best_fitness={row['final_best_fitness']:.6f}, "
                f"active_rules={row['final_active_rules']}"
            )
            for row in completed_folds
        ]
        or ["- none"]
    )
    lines.append("")
    lines.append("Partial folds:")
    lines.extend(
        [
            (
                f"- config {row['config_index']} fold {row['fold_index']}: "
                f"gen {row['highest_generation']}, best_fitness={row['final_best_fitness']:.6f}, "
                f"active_rules={row['final_active_rules']}"
            )
            for row in partial_folds
        ]
        or ["- none"]
    )
    lines.append("")
    lines.append(summary["note"])
    (run_dir / "partial_results_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    plt.figure(figsize=(10, 5.5))
    for (config_index, fold_index), rows in sorted(per_fold_generations.items()):
        x = [row["generation"] for row in rows]
        y = [row["best_fitness"] for row in rows]
        linestyle = "-" if max(x) >= 80 else "--"
        plt.plot(x, y, linewidth=1.8, linestyle=linestyle, label=f"C{config_index}-F{fold_index}")
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title(f"Partial Convergence Recovery: {run_dir.name}")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(run_dir / "partial_convergence_plot.png", dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Recover partial artifacts from an interrupted GA-ANFIS run.")
    parser.add_argument("run_dir", help="Path to the run directory containing train.log")
    args = parser.parse_args()
    build_artifacts(Path(args.run_dir))


if __name__ == "__main__":
    main()
