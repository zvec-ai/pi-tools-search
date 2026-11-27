"""Export the BFCL v3 tool corpus and query set for the retrieval benchmark.

Downloads the Berkeley Function Calling Leaderboard v3 categories from
Hugging Face, de-duplicates them by function name, and sanitizes the names into
ids. Needs nothing but a Python 3 install and network access. The output is
what the TypeScript harness consumes:

    corpus.json   one entry per unique BFCL function (the retrieval corpus)
    queries.json  one entry per BFCL question with the acceptable tool names

Usage:
    python3 benchmarks/export_dataset.py
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any

BASE_URL = (
    "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"
)
HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
OUT_DIR = HERE

CATEGORY_FILES = {
    "simple": "BFCL_v3_simple.json",
    "live_simple": "BFCL_v3_live_simple.json",
    "live_multiple": "BFCL_v3_live_multiple.json",
    "irrelevance": "BFCL_v3_live_irrelevance.json",
}
ANSWER_FILES = {
    "simple": "possible_answer/BFCL_v3_simple.json",
    "live_simple": "possible_answer/BFCL_v3_live_simple.json",
    "live_multiple": "possible_answer/BFCL_v3_live_multiple.json",
}
POOL_CATEGORIES = ("simple", "live_simple", "live_multiple", "irrelevance")
QUERY_CATEGORIES = ("simple", "live_simple", "live_multiple")


def sanitize_name(name: str) -> str:
    """Replace anything outside `[a-zA-Z0-9_-]`, prefix a leading digit, cap at 64."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"tool_{cleaned}"
    return cleaned[:64]


def _download(relative_path: str) -> Path:
    target = DATA_DIR / relative_path
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{relative_path}"
    with urllib.request.urlopen(url, timeout=300) as response:  # noqa: S310 - fixed https URL
        target.write_bytes(response.read())
    return target


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_category(category: str) -> list[dict[str, Any]]:
    entries = _load_jsonl(_download(CATEGORY_FILES[category]))
    answers: dict[str, Any] = {}
    if category in ANSWER_FILES:
        for record in _load_jsonl(_download(ANSWER_FILES[category])):
            answers[record["id"]] = record.get("ground_truth", [])

    normalized = []
    for entry in entries:
        question = entry["question"]
        # Some BFCL entries open the first turn with a system message (`[system,
        # user]`); taking `question[0][0]` then indexed the system prompt as the
        # query, which is unmatchable by construction. Score the last user turn
        # instead, falling back to whatever the entry does have.
        messages = question[0] if question else []
        text = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            messages[0]["content"] if messages else "",
        )
        normalized.append(
            {
                "id": entry["id"],
                "category": category,
                "question": text,
                "functions": entry.get("function", []),
                "ground_truth": answers.get(entry["id"]),
            }
        )
    return normalized


def resolve_expected(name: str, corpus: dict[str, dict[str, Any]]) -> str | None:
    """Map a ground-truth name onto a corpus id.

    BFCL sometimes drops the namespace from the answer (`find_closest` for the
    schema `restaurant_search.find_closest`), so a raw string comparison scores
    such a question wrong no matter what the ranker did. For retrieval we can
    resolve the intent instead: exact match first, then a unique `*_name` suffix
    match. Unresolvable questions are dropped and counted rather than silently
    kept as guaranteed misses.
    """
    if name in corpus:
        return name
    suffixes = [key for key in corpus if key.endswith(f"_{name}")]
    return suffixes[0] if len(suffixes) == 1 else None


def main() -> None:
    corpus: dict[str, dict[str, Any]] = {}
    queries: list[dict[str, Any]] = []
    dropped: list[str] = []

    for category in POOL_CATEGORIES:
        entries = load_category(category)
        for entry in entries:
            for function in entry["functions"]:
                corpus.setdefault(
                    sanitize_name(function["name"]),
                    {
                        "id": sanitize_name(function["name"]),
                        "name": function["name"],
                        "description": function.get("description", ""),
                        "parameters": function.get("parameters", {}) or {},
                    },
                )
        if category not in QUERY_CATEGORIES:
            continue
        for entry in entries:
            expected = []
            for call in entry["ground_truth"] or []:
                for function_name in call:
                    resolved = resolve_expected(sanitize_name(function_name), corpus)
                    if resolved:
                        expected.append(resolved)
            expected = sorted(set(expected))
            if not expected:
                dropped.append(entry["id"])
                continue
            queries.append(
                {
                    "id": entry["id"],
                    "category": category,
                    "query": entry["question"],
                    "expected": expected,
                }
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "corpus.json").write_text(json.dumps(list(corpus.values()), indent=1))
    (OUT_DIR / "queries.json").write_text(json.dumps(queries, indent=1))

    by_category: dict[str, int] = {}
    for query in queries:
        by_category[query["category"]] = by_category.get(query["category"], 0) + 1
    print(f"corpus tools: {len(corpus)}")
    print(f"queries: {len(queries)} {by_category}")
    print(f"multi-answer queries: {sum(1 for q in queries if len(q['expected']) > 1)}")
    print(f"dropped (unresolvable ground truth): {len(dropped)} {dropped[:5]}")


if __name__ == "__main__":
    main()
