#!/usr/bin/env python3
"""How many prompt tokens each loading strategy costs, as the tool corpus grows.

A single-turn session (`Reply with exactly: ok`, no tool is called) isolates the
cost of *declaring* tools from the cost of the conversation:

    prompt_tokens(N tools) − prompt_tokens(0 tools) = the tool declarations

Sizes are measured in `direct` mode (every tool declared) and in `deferred`
mode (only `tool_search` declared). The direct curve is then fitted linearly
and extrapolated to the full BFCL corpus, which does not fit in a context
window — that is exactly the point of deferring.

Usage: python3 benchmarks/run_token_scaling.py
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpus.json"
EXTENSION = HERE / "bench_extension.ts"
ZVEC_EXTENSION = (HERE / ".." / "src" / "index.ts").resolve()
SPEC_DIR = HERE / ".e2e"
OUT = HERE / "results" / "token_scaling.json"

SIZES = [0, 40, 100, 200, 400]
FULL_CORPUS = 1094
SEED = 20261023
TIMEOUT = 240
PROMPT = "Reply with exactly: ok"


def run(spec_path: Path | None, extensions: list[Path]) -> dict:
    command = [
        "pi", "--no-session", "--no-builtin-tools", "--no-skills", "--no-context-files",
        "--no-mcp", "--no-extensions",
    ]
    for extension in extensions:
        command += ["-e", str(extension)]
    command += ["--mode", "json", "-p", PROMPT]

    env = dict(os.environ)
    if spec_path:
        env["PI_BENCH_SPEC"] = str(spec_path)

    started = time.time()
    completed = subprocess.run(
        command, capture_output=True, text=True, timeout=TIMEOUT, env=env, cwd=str(HERE)
    )
    events = []
    for line in completed.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    messages = []
    for event in events:
        if isinstance(event.get("messages"), list):
            messages = event["messages"]

    first = next((m for m in messages if m.get("role") == "assistant"), {})
    usage = first.get("usage") or {}
    prompt_tokens = (
        int(usage.get("input", 0)) + int(usage.get("cacheRead", 0)) + int(usage.get("cacheWrite", 0))
    )
    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": int(usage.get("output", 0)),
        "seconds": round(time.time() - started, 2),
        "ok": completed.returncode == 0 and prompt_tokens > 0,
        "stderr_tail": completed.stderr.strip().splitlines()[-1:] if completed.returncode else [],
    }


def write_spec(size: int, tools: list[dict], mode: str) -> Path:
    SPEC_DIR.mkdir(exist_ok=True)
    path = SPEC_DIR / f"tokens-{mode}-{size}.json"
    path.write_text(
        json.dumps(
            {
                "mode": mode,
                "tools": [
                    {
                        "name": tool["id"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters", {}),
                    }
                    for tool in tools
                ],
            },
            ensure_ascii=False,
        )
    )
    return path


def main() -> int:
    corpus = json.loads(CORPUS.read_text())
    # BFCL really does contain a function named `tool_search`; registering it
    # next to the extension's own `tool_search` is a hard conflict in Pi, so the
    # fixture leaves it out of the corpus.
    corpus = [tool for tool in corpus if tool["id"] != "tool_search"]
    random.Random(SEED).shuffle(corpus)

    rows = []
    for size in SIZES:
        tools = corpus[:size]
        for mode in ("direct", "deferred"):
            spec = write_spec(size, tools, mode)
            extensions = [EXTENSION] if mode == "direct" else [EXTENSION, ZVEC_EXTENSION]
            result = run(spec, extensions)
            row = {"tools": size, "mode": mode, **result}
            rows.append(row)
            print(
                f"{size:5d} tools  {mode:8} prompt_tokens={result['prompt_tokens']:7d}  "
                f"{result['seconds']:5.1f}s  ok={result['ok']}",
                flush=True,
            )

    empty = next(row for row in rows if row["tools"] == 0 and row["mode"] == "direct")
    baseline = empty["prompt_tokens"]

    # Token cost of the declarations themselves, and a linear fit to extrapolate.
    direct_points = [
        (row["tools"], row["prompt_tokens"] - baseline)
        for row in rows
        if row["mode"] == "direct" and row["tools"] > 0
    ]
    n = len(direct_points)
    mean_x = sum(x for x, _ in direct_points) / n
    mean_y = sum(y for _, y in direct_points) / n
    slope = sum((x - mean_x) * (y - mean_y) for x, y in direct_points) / sum(
        (x - mean_x) ** 2 for x, _ in direct_points
    )
    intercept = mean_y - slope * mean_x

    deferred = {
        row["tools"]: row["prompt_tokens"]
        for row in rows
        if row["mode"] == "deferred" and row["tools"] > 0
    }
    deferred_flat = sum(deferred.values()) / len(deferred)

    def direct_at(size: int) -> float:
        return baseline + intercept + slope * size

    summary = {
        "baseline_prompt_tokens_without_tools": baseline,
        "tokens_per_tool": round(slope, 2),
        "direct_fit": {"intercept": round(intercept, 1), "slope_per_tool": round(slope, 2)},
        "deferred_prompt_tokens": round(deferred_flat, 1),
        "measured": [
            {
                "tools": row["tools"],
                "direct_prompt_tokens": next(
                    r["prompt_tokens"] for r in rows if r["mode"] == "direct" and r["tools"] == row["tools"]
                ),
                "deferred_prompt_tokens": row["prompt_tokens"],
                "saved_tokens_per_turn": (
                    next(r["prompt_tokens"] for r in rows if r["mode"] == "direct" and r["tools"] == row["tools"])
                    - row["prompt_tokens"]
                ),
                "saved_fraction": round(
                    1
                    - row["prompt_tokens"]
                    / next(
                        r["prompt_tokens"]
                        for r in rows
                        if r["mode"] == "direct" and r["tools"] == row["tools"]
                    ),
                    4,
                ),
            }
            for row in rows
            if row["mode"] == "deferred" and row["tools"] > 0
        ],
        "projection": [
            {
                "tools": size,
                "direct_prompt_tokens": round(direct_at(size)),
                "deferred_prompt_tokens": round(deferred_flat),
                "saved_tokens_per_turn": round(direct_at(size) - deferred_flat),
                "saved_fraction": round(1 - deferred_flat / direct_at(size), 4),
            }
            for size in (40, 100, 200, 400, 800, FULL_CORPUS)
        ],
    }

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "meta": {
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "prompt": PROMPT,
                    "note": "single-turn session, no tool call; prompt tokens = system + tool declarations",
                    "corpus": "BFCL v3 function_pool subset, seed 20261023",
                },
                "rows": rows,
                "summary": summary,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print("\n" + json.dumps(summary, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
