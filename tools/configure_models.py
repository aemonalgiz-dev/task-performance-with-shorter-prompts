"""Register a revision-pinned local Hugging Face snapshot for the study runners."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelSpec:
    repository: str
    revision: str

    @classmethod
    def read(cls, obj: object) -> ModelSpec:
        if not isinstance(obj, dict):
            raise TypeError("Expected a model mapping")
        repo, revision = obj.get("repository"), obj.get("revision")
        if not isinstance(repo, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise ValueError("Invalid model identifier")
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Invalid pinned model revision")
        return cls(repo, revision)


def register(alias: str, spec: ModelSpec, download: bool) -> None:
    from huggingface_hub import snapshot_download

    cache = Path(
        snapshot_download(
            repo_id=spec.repository,
            revision=spec.revision,
            local_files_only=not download,
        )
    )
    if cache.name != spec.revision or not (cache / "config.json").is_file():
        raise ValueError(f"Missing pinned model configuration for {alias}")
    index = cache / "model.safetensors.index.json"
    if index.is_file():
        index_data = json.loads(index.read_bytes())["weight_map"]
        missing = sorted(
            {
                str(filename)
                for filename in index_data.values()
                if not (cache / filename).is_file()
            }
        )
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} model shards for {alias}")
    elif not (cache / "model.safetensors").is_file():
        raise FileNotFoundError(f"No safetensors checkpoint found for {alias}")
    path = ROOT / "results" / "model_manifest" / f"{alias}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"model": spec.repository, "sha": spec.revision, "path": str(cache)},
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    print(f"{alias}  {spec.revision}")


def main() -> None:
    all_models = json.loads((ROOT / "study_inputs" / "models.json").read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models", nargs="+", choices=sorted(all_models), help="Published study aliases"
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow downloading the complete pinned weights",
    )
    args = parser.parse_args()
    for name in args.models:
        register(name, ModelSpec.read(all_models[name]), args.download)


if __name__ == "__main__":
    main()
