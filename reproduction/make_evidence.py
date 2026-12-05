"""Optional rebuild from an original context_tasks archive, including the scorer wheels."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import runpy
import zlib
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from verify import ARMS, DRAWS, N_SOURCES, TASKS


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def csv_bytes(rows: list[dict[str, object]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def code_line(text: str) -> str:
    return next((line for line in text.lstrip("\n").split("\n")
                 if not any(marker in line for marker in ("`", "#", "//"))), "")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="original experiments/context_tasks directory")
    parser.add_argument("out", type=Path, help="directory for numerical release evidence")
    options = parser.parse_args()
    archive, out = options.archive.resolve(), options.out.resolve()
    panel_path = archive / "panel.jsonl"
    report_path = archive / "report/summary.json"
    raw_paths = sorted((archive / "raw").glob("*/part_*_of_*.jsonl"))
    if len(raw_paths) != 7:
        raise ValueError("Expected all seven original raw shards")
    cases = {r["id"]: r for r in map(json.loads, panel_path.read_bytes().splitlines())}
    report = json.loads(report_path.read_bytes())
    models = list(report["models"])
    if len(models) != 4 or report["bootstrap_draws"] != DRAWS or report["status"] != "final":
        raise ValueError("Expected the final four-model primary study")
    pins = report["models"][models[0]]["hashes"]
    for name, expected in pins.items():
        if digest((archive / name).read_bytes()) != expected:
            raise ValueError(f"Archived source hash mismatch for {name}")
    score = runpy.run_path(str(archive / "panel.py"))["score"]
    raw = {}
    for path in raw_paths:
        for r in map(json.loads, path.read_bytes().splitlines()):
            key = (path.parent.name, r["id"], r["arm"])
            if key in raw:
                raise ValueError(f"Duplicate raw key {key}")
            raw[key] = r
    if len(raw) != 1792:
        raise ValueError("Expected 1,792 registered primary generations")
    primary: list[dict[str, object]] = []
    code: list[dict[str, object]] = []
    seeds = {}
    bank = bytearray()
    for task, arm in zip(TASKS, ARMS):
        pooled = report["splits"]["held_out"][task]["pooled"]
        ids = pooled["ids"]
        if (len(ids) != N_SOURCES or len(set(ids)) != N_SOURCES or pooled["observations"] != 64
                or report["selection"]["tasks"][task]["selected"] != arm):
            raise ValueError(f"Wrong held-out cohort or policy for {task}")
        seed = int.from_bytes(hashlib.sha256("|".join(ids).encode()).digest()[:8], "big")
        seeds[task] = seed
        draws = np.random.default_rng(seed).multinomial(N_SOURCES, [1 / N_SOURCES] * N_SOURCES, DRAWS)
        bank.extend(draws.astype(np.uint8).tobytes())
        values = np.zeros((N_SOURCES, len(models), 2, 3))
        for i, item in enumerate(ids):
            for j, model in enumerate(models):
                base, selected = (raw[model, item, a] for a in ("full", arm))
                case = cases[item]
                entry: dict[str, object] = {"task": task, "source": i, "model": model, "other": arm}
                for k, (label, row) in enumerate((("full", base), ("other", selected))):
                    if row["index"] >= 32 or row["index"] % 4 not in (1, 2) or row["task"] != task:
                        raise ValueError("Unexpected source in held-out cohort")
                    result = score(case, row["output"])["score"]
                    if result != row["score"]:
                        raise ValueError("Archived score differs from rescoring")
                    for h, field in enumerate(("score", "seconds", "matrix_flops")):
                        values[i, j, k, h] = row[field]
                        entry[f"{label}_{field}"] = row[field]
                primary.append(entry)
                if task != "lcc":
                    continue
                refs = case["answers"]
                if len(refs) != 1:
                    raise ValueError("Expected one reference line per code cursor")
                for candidate in ("paper", "headtail_half"):
                    other = raw[model, item, candidate]
                    left, right = base["output"], other["output"]
                    lines = code_line(left), code_line(right)
                    full_ok, other_ok = (line in refs for line in lines)
                    trimmed = tuple(line.strip() == refs[0].strip() for line in lines)
                    sel = other["selection"]
                    kept_source = sel["selected_context_id"] == sel["context_id"]
                    if candidate == "paper" and sel["fallback"] != kept_source:
                        raise ValueError("Fallback flag differs from retained source digest")
                    if (full_ok, other_ok) != (base["exact_line"], other["exact_line"]):
                        raise ValueError("Independent literal-line evaluation differs from archive")
                    if trimmed != (base["trimmed_exact_line"], other["trimmed_exact_line"]):
                        raise ValueError("Independent whitespace-trimmed check differs from archive")
                    code.append({"source": i, "dataset": case["metadata"]["dataset"], "model": model,
                                 "other": candidate, "full_tokens": base["prompt_tokens"],
                                 "other_tokens": other["prompt_tokens"],
                                 "kept_full_source": int(kept_source),
                                 "full_seconds": base["seconds"], "other_seconds": other["seconds"],
                                 "same_output": int(left.encode() == right.encode()),
                                 "same_line": int(lines[0] == lines[1]),
                                 "full_output_gold": int(left in refs), "other_output_gold": int(right in refs),
                                 "full_line_gold": int(full_ok), "other_line_gold": int(other_ok),
                                 "full_trimmed_gold": int(trimmed[0]), "other_trimmed_gold": int(trimmed[1])})
        reference = pooled["paired"][arm + "_vs_full"]
        for h, metric in enumerate(("score_delta", "request_saved_pct", "matrix_flops_saved_pct")):
            by_source = values[:, :, :, h].mean(axis=1)
            means = np.vstack((by_source.mean(axis=0), (draws / N_SOURCES) @ by_source))
            effects = 100 * (means[:, 1] - means[:, 0] if h == 0 else 1 - means[:, 1] / means[:, 0])
            observed = [effects[0], *np.quantile(effects[1:], [.025, .975])]
            expected = [reference[metric]["value"], *reference[metric]["ci95"]]
            np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-9)
    blobs = {"primary.csv": csv_bytes(primary), "code.csv": csv_bytes(code),
             "draws.zlib": zlib.compress(bank, level=9)}
    provenance = {
        "source_sha256": {p.relative_to(archive).as_posix(): digest(p.read_bytes()) for p in [
            panel_path, report_path, archive / "protocol.json", archive / "selection_lock.json",
            *(archive / p for p in ("run.py", "selection.py", "panel.py")), *raw_paths]},
        "model_revisions": {m: report["models"][m]["revision"] for m in models},
        "bootstrap_task_order": list(TASKS), "numpy_multinomial_seeds": seeds,
        "draws_per_task": DRAWS, "sources_per_task": N_SOURCES,
        "release_sha256": {name: digest(data) for name, data in blobs.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, data in blobs.items():
        (out / name).write_bytes(data)
    (out / "provenance.json").write_bytes((json.dumps(provenance, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
