"""Restore byte-identical study panels using public archives and frozen case IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TypedDict, cast

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments" / "context_tasks"
SPECS = ROOT / "study_inputs"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "transfer"))
sys.path.insert(0, str(BASE / "classification_confirm"))
from freeze_panel import normalized
from panel import digest, from_longbench, ledger
from panel_transfer import ARCHIVES, govreport, transit

LONGBENCH = (
    "https://huggingface.co/datasets/zai-org/LongBench/resolve/"
    "5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip"
)


class StudyCase(TypedDict):
    id: str
    task: str
    context: str
    query: str
    answers: list[object]
    metadata: dict[str, object]


def checksum(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def manifest(path: Path) -> dict[str, object]:
    result: object = json.loads(path.read_bytes())
    if not isinstance(result, dict):
        raise TypeError(f"Expected a JSON object in {path.name}")
    return cast(dict[str, object], result)


def string_list(values: object) -> list[str]:
    if not isinstance(values, list) or not all(isinstance(x, str) for x in values):
        raise ValueError("Expected an array of strings")
    return cast(list[str], values)


def checked_archive(path: Path, url: str, expected: str, download: bool) -> Path:
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"Supply {path.name} in --source-dir or pass --download. Source: {url}"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as src, part.open("wb") as dst:
            while chunk := src.read(1024 * 1024):
                dst.write(chunk)
        if checksum(part) != expected:
            raise ValueError(f"Downloaded checksum differs for {path.name}")
        part.replace(path)
    if checksum(path) != expected:
        raise ValueError(f"Source checksum differs for {path.name}")
    return path


def publish(rows: Iterable[StudyCase], folder: Path, ascii_only: bool) -> None:
    expected = manifest(folder / "manifest.json")["panel_sha256"]
    payload = b"".join(
        (json.dumps(row, ensure_ascii=ascii_only) + "\n").encode() for row in rows
    )
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(
            f"Reconstructed bytes disagree with the registered digest in {folder.name}"
        )
    path = folder / "panel.jsonl"
    if path.exists():
        if checksum(path) != expected:
            raise FileExistsError(f"A different panel already exists at {path}")
    else:
        part = path.with_suffix(".jsonl.part")
        part.write_bytes(payload)
        part.replace(path)
    print(f"{folder.relative_to(ROOT)}/panel.jsonl  {expected}")


def restore_longbench(source_dir: Path, download: bool) -> None:
    primary = manifest(BASE / "manifest.json")
    archive = checked_archive(
        source_dir / "data.zip", LONGBENCH, str(primary["archive_sha256"]), download
    )
    originals: dict[str, dict[str, object]] = {}
    with zipfile.ZipFile(archive) as z:
        for name in ("trec", "multi_news", "lcc", "repobench-p"):
            for line in z.read(f"data/{name}.jsonl").splitlines():
                entry: dict[str, object] = json.loads(line)
                originals[str(entry["_id"])] = entry
    counts = manifest(SPECS / "primary_token_counts.json")
    primary_rows: list[StudyCase] = []
    for case_id in string_list(primary["ordered_ids"]):
        row: StudyCase
        if case_id.startswith("receiving-v2-"):
            row = ledger(int(case_id.rsplit("-", 1)[1]))
        else:
            row = from_longbench(originals[case_id])
        values = counts[case_id]
        if (
            not isinstance(values, list)
            or len(values) != 3
            or not all(type(v) is int and v > 0 for v in values)
        ):
            raise ValueError(f"Invalid native token counts for {case_id}")
        source_tokens, prompt_tokens, reference_tokens = values
        row["metadata"].update(
            context_sha256=digest(row["context"]),
            context_tokens=source_tokens,
            full_prompt_tokens=prompt_tokens,
            context_chars=len(row["context"]),
            reference_tokens=reference_tokens,
        )
        primary_rows.append(row)
    publish(primary_rows, BASE, ascii_only=False)
    folder = BASE / "classification_confirm"
    ids = string_list(manifest(folder / "protocol.json")["ordered_ids"])
    confirmation_rows: list[StudyCase] = []
    for index, case_id in enumerate(ids):
        row = from_longbench(originals[case_id])
        row["metadata"].update(
            normalized_target_sha256=digest(normalized(row["query"])),
            context_sha256=digest(row["context"]),
            confirm_index=index,
        )
        confirmation_rows.append(row)
    publish(confirmation_rows, folder, ascii_only=True)


class RegisteredLengths:
    """Replay the frozen tokenizer lengths when reconstructing already selected inputs."""

    def __init__(self, values: Mapping[str, object]) -> None:
        self.counts: dict[str, int] = {}
        for key, value in values.items():
            if len(key) != 64 or type(value) is not int or value <= 0:
                raise ValueError("Invalid registered input-length entry")
            self.counts[key] = value

    def encode(self, text: str, *, add_special_tokens: bool) -> range:
        if add_special_tokens:
            raise ValueError("The frozen source counts exclude special tokens")
        # The original builder uses only len(encode(...)). Unregistered reports
        # receive length 0 and therefore fail its 8192-token inclusion threshold.
        return range(self.counts.get(digest(text), 0))


def restore_transfer(source_dir: Path, download: bool) -> None:
    folder = BASE / "transfer"
    for name, (url, expected) in ARCHIVES.items():
        checked_archive(source_dir / name, url, expected, download)
    counts = RegisteredLengths(manifest(SPECS / "transfer_token_counts.json"))
    forbidden = set(
        string_list(json.loads((SPECS / "prior_context_hashes.json").read_bytes()))
    )
    reports, _ = govreport(source_dir / "gov-report.tar.gz", counts, forbidden)
    schedules, _ = transit(source_dir / "mbta_20241112.zip", counts)
    rows: list[StudyCase] = [
        r for pair in zip(reports, schedules, strict=True) for r in pair
    ]
    for row in rows:
        answer = row["answers"][0]
        reference = (
            answer
            if isinstance(answer, str)
            else json.dumps(answer, ensure_ascii=False)
        )
        src, ref = digest(row["context"]), digest(reference)
        if src not in counts.counts or ref not in counts.counts:
            raise ValueError(
                f"Unregistered transfer input or reference for {row['id']}"
            )
        row["metadata"].update(
            context_sha256=src,
            reference_sha256=ref,
            reference_tokens=counts.counts[ref],
        )
    publish(rows, folder, ascii_only=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel", choices=("longbench", "transfer", "all"), default="all"
    )
    parser.add_argument("--source-dir", type=Path, default=ROOT / ".local" / "sources")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing public archives and verify SHA-256",
    )
    args = parser.parse_args()
    if args.panel in ("all", "longbench"):
        restore_longbench(args.source_dir, args.download)
    if args.panel in ("all", "transfer"):
        restore_transfer(args.source_dir, args.download)


if __name__ == "__main__":
    main()
