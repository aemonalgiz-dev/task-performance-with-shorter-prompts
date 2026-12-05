"""Run selector and scoring checks with no weights, downloads or third-party packages."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "context_tasks"))
from panel import ledger, score
from selection import prepare


class ExampleTokenizer:
    """One Unicode character per test token; the experiments use native model tokenizers."""

    is_fast = False

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        if add_special_tokens:
            raise ValueError("Unexpected special tokens in source span")
        return list(map(ord, text))

    def decode(self, ids: list[int], *, clean_up_tokenization_spaces: bool) -> str:
        if clean_up_tokenization_spaces:
            raise ValueError("Unexpected whitespace normalization")
        return "".join(map(chr, ids))

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> list[int]:
        if (
            not tokenize
            or not add_generation_prompt
            or enable_thinking
            or len(messages) != 1
        ):
            raise ValueError("Unexpected prompt parameters")
        return self.encode(messages[0]["content"], add_special_tokens=False)


def main() -> None:
    case = ledger(0)
    answer = case["answers"][0]
    if (
        score(case, json.dumps(answer))["score"] != 1
        or score(case, json.dumps(answer[1:]))["score"] != 0
    ):
        raise RuntimeError("Strict record scorer failed")
    tok = ExampleTokenizer()
    visible = {
        n: case[n]
        for n in (
            "id",
            "task",
            "context",
            "query",
            "retrieval_query",
            "prefix",
            "suffix",
        )
    }
    for mode in ("full", "paper", "task_half", "headtail_half"):
        ids, meta = prepare(tok, visible, mode)
        message = tok.decode(ids, clean_up_tokenization_spaces=False)
        if not message.startswith(case["prefix"]) or not message.endswith(
            case["suffix"]
        ):
            raise RuntimeError(f"{mode} lost the protected prompt")
        total, kept = meta["full_context_tokens"], meta["retained_context_tokens"]
        if (
            mode == "full"
            and (
                kept != total
                or message != case["prefix"] + case["context"] + case["suffix"]
            )
        ) or (
            mode in ("task_half", "headtail_half")
            and (total + 1) // 2 - kept not in (0, 1, 2)
        ):
            raise RuntimeError(f"{mode} violated its source-token budget")
        print(f"{mode:14} {kept:6} of {total} fixture source tokens")
    print("All four selector paths and exact record scoring passed.")


if __name__ == "__main__":
    main()
