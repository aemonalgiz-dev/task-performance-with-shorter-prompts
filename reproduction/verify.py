"""Reproduce the paper's primary task comparisons and the code agreement audit."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import zlib
from argparse import ArgumentParser
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = ("trec", "multi_news", "lcc", "extraction")
ARMS = ("paper", "task_half", "headtail_half", "task_half")
N_SOURCES = 16
DRAWS = 20_000
Row = dict[str, str]


def read_rows(name: str) -> list[Row]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def paired_effect(full: float, other: float, saving: bool) -> float:
    return 100 * (1 - other / full if saving else other - full)


def percentile(ordered: list[float], fraction: float) -> float:
    pos = (len(ordered) - 1) * fraction
    left = math.floor(pos)
    return ordered[left] + (pos - left) * (ordered[math.ceil(pos)] - ordered[left])


def comparison(rows: Sequence[Row], field: str, weights: Sequence[bytes], saving: bool) -> list[float]:
    """Average within source first, then resample whole sources with their four models."""
    clusters: dict[int, list[Row]] = defaultdict(list)
    for row in rows:
        clusters[int(row["source"])].append(row)
    if set(clusters) != set(range(N_SOURCES)) or any(
        len(group) != 4 or len({r["model"] for r in group}) != 4 for group in clusters.values()
    ):
        raise ValueError("Expected four distinct models for every held-out source")
    arms = [[statistics.mean(float(row[f"{arm}_{field}"]) for row in clusters[i])
             for i in range(N_SOURCES)] for arm in ("full", "other")]
    full, other = arms
    means = [statistics.mean(values) for values in arms]
    effects = sorted(paired_effect(sum(v * n for v, n in zip(full, draw)) / N_SOURCES,
                                   sum(v * n for v, n in zip(other, draw)) / N_SOURCES, saving)
                     for draw in weights)
    return [*means, paired_effect(means[0], means[1], saving), percentile(effects, .025), percentile(effects, .975)]


def audit_counts(rows: list[Row]) -> dict[str, int]:
    flags = ("same_output", "same_line", "full_output_gold", "other_output_gold",
             "full_line_gold", "other_line_gold", "full_trimmed_gold", "other_trimmed_gold", "kept_full_source")
    counts: Counter[str] = Counter()
    shortened_sources: set[str] = set()
    for row in rows:
        if any(row[k] not in {"0", "1"} for k in flags):
            raise ValueError("Unexpected code-audit flag")
        full, other = int(row["full_line_gold"]), int(row["other_line_gold"])
        shorter = int(row["other_tokens"]) < int(row["full_tokens"])
        if shorter:
            shortened_sources.add(row["source"])
        counts.update({k: int(row[k]) for k in flags})
        counts.update({"pairs": 1, "shorter": int(shorter),
                       "same_output_when_shorter": int(shorter) * int(row["same_output"]),
                       "other_line_gold_with_full_source": other * int(row["kept_full_source"]),
                       "both_lines_gold": full * other, "only_full_line_gold": full * (1 - other),
                       "only_other_line_gold": (1 - full) * other, "neither_line_gold": (1 - full) * (1 - other)})
    counts["distinct_sources_shortened"] = len(shortened_sources)
    return dict(counts)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print machine-readable results")
    options = parser.parse_args()
    manifest = json.loads((HERE / "provenance.json").read_bytes())
    for name, expected in manifest["release_sha256"].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}")
    primary = read_rows("primary.csv")
    code = read_rows("code.csv")
    if len(primary) != 256 or len(code) != 128:
        raise ValueError("Unexpected number of primary or code observations")
    packed = zlib.decompress((HERE / "draws.zlib").read_bytes())
    if len(packed) != len(TASKS) * DRAWS * N_SOURCES:
        raise ValueError("Invalid source resampling table")
    draws = [packed[i:i + N_SOURCES] for i in range(0, len(packed), N_SOURCES)]
    if any(sum(draw) != N_SOURCES for draw in draws):
        raise ValueError("Invalid source weights")
    primary_metrics: dict[str, dict[str, list[float]]] = {}
    for i, (task, arm) in enumerate(zip(TASKS, ARMS)):
        group = [r for r in primary if r["task"] == task and r["other"] == arm]
        weights = draws[i * DRAWS:(i + 1) * DRAWS]
        primary_metrics[task] = {field: comparison(group, field, weights, field != "score")
                                 for field in ("score", "seconds", "matrix_flops")}
    code_draws = draws[2 * DRAWS:3 * DRAWS]
    audit: dict[str, dict[str, int]] = {}
    gold: dict[str, list[float]] = {}
    code_time: dict[str, list[float]] = {}
    for arm in ("paper", "headtail_half"):
        group = [r for r in code if r["other"] == arm]
        audit[arm] = audit_counts(group)
        gold[arm] = comparison(group, "line_gold", code_draws, saving=False)
        code_time[arm] = comparison(group, "seconds", code_draws, saving=True)
    if options.json:
        print(json.dumps({"effect_columns": ["full_mean", "other_mean", "effect", "ci_low", "ci_high"],
                          "primary": primary_metrics, "code": audit, "code_line_gold": gold,
                          "code_time": code_time}, indent=2))
        return
    for task, metrics in primary_metrics.items():
        print(task, "(full vs", ARMS[TASKS.index(task)] + ")")
        for metric, (full, other, effect, lo, hi) in metrics.items():
            print(f"  {metric:13s} {full:.5g} -> {other:.5g}; effect {effect:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    for arm, counts in audit.items():
        print(f"Code full vs {arm}:", json.dumps(counts, sort_keys=True))
        print(f"  Scored-line match change {gold[arm][2]:+.2f} pp [{gold[arm][3]:+.2f}, {gold[arm][4]:+.2f}]")
        print(f"  Seconds per request {code_time[arm][0]:.2f} -> {code_time[arm][1]:.2f}")


if __name__ == "__main__":
    main()
