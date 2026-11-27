#!/usr/bin/env python3
"""End-to-end test in a real Pi session: declare every tool up front vs defer
them and rank with one of five measured `tool_search` setups.

The question this answers is the one a user actually asks: "if I install
pi-tools-search, what changes?" So the modes are:

  direct         all N tools are declared to the model on every turn (the cost
                 ceiling of §1; not one of the five measured arms)
  bm25           deferred; Pi's built-in `tool_search` (BM25) — the default a
                 user already has
  zvec           deferred; pi-tools-search on its shipped default, the local
                 Bekko static INT8 table (256-d)
  zveclocalqwen  the same ranker on a local Qwen3-Embedding 0.6B (q8, 1024-d)
  zvecpotion     the same ranker on the dependency-free potion-code static table
  zvecqwen       the same ranker on Bailian's hosted `qwen3.7-text-embedding`

Same model, same prompts, same stub tools, same corpus, same query set, and
every zvec arm ranks the *same* text — the `query` the model writes for
`tool_search`, which is the only text the built-in BM25 can rank either — so
the embedding table is the only variable. That is what makes the token /
accuracy / latency numbers comparable.

Two numbers are reported per arm, because they answer different questions:

  retrieval_hit  the correct tool appeared in what `tool_search` loaded
                 (a ranker property, independent of the model's final choice)
  accuracy       the model actually called the correct tool
                 (what the user sees; bounded above by retrieval_hit)

Usage:
    python3 benchmarks/run_e2e.py                       # 200 tools x 100 queries
    python3 benchmarks/run_e2e.py --tools 400 --queries 120 --jobs 6
    python3 benchmarks/run_e2e.py --modes bm25,zvec     # skip the direct arm

    # The whole instrument, aligned with the offline retrieval bench
    # (`run_retrieval.ts`, 1,094 tools x 1,710 queries):
    python3 benchmarks/run_e2e.py --tools all --queries all --categories all

`PI_BIN` chooses the binary under test (default: `pi` from PATH). The built-in
BM25 arm is whatever that binary ships, so the version is recorded in the
result's `meta.pi_version`. The report's baseline is Pi 1.5.0.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpus.json"
QUERIES = HERE / "queries.json"
BENCH_EXTENSION = HERE / "bench_extension.ts"
ZVEC_EXTENSION = (HERE / ".." / "src" / "index.ts").resolve()
SPEC_DIR = HERE / ".e2e"
STORE_DIR = HERE / ".zvec-index" / "e2e"
# `BENCH_STORE_DIR` moves the whole store tree so a throwaway experiment (a
# concurrency probe, a second build profile) never shares a directory with the
# measurement that is writing numbers.
STORE_ROOT = Path(os.environ.get("BENCH_STORE_DIR") or STORE_DIR)
OUT = HERE / "results" / "e2e_results.json"

DEFAULT_TOOLS = 200
DEFAULT_QUERIES = 100
DEFAULT_JOBS = 4
SEED = 20261023
TIMEOUT = 300

# `--no-extensions` keeps every installed extension out of the measurement;
# explicit `-e` paths still load, which is also how Pi's built-in tool_search
# gets in (`builtin:tool-search`).
#
# `PI_BIN` picks the binary. The built-in BM25 arm *is* whatever this binary
# ships, so the version is a measurement input: the report's baseline is 1.5.0,
# and taking it from PATH is how a run silently measures an older build.
PI_BIN = os.environ.get("PI_BIN") or "pi"
# The chat model is a measurement input too: pinning it keeps an arm run today
# comparable with the arms already in the result file, whose rows carry the
# model that answered them.
PI_MODEL = os.environ.get("PI_MODEL")
BASE_COMMAND = [
    PI_BIN,
    *(["--model", PI_MODEL] if PI_MODEL else []),
    "--no-session",
    "--no-builtin-tools",
    "--no-skills",
    "--no-context-files",
    "--no-mcp",
    "--no-extensions",
]


def pi_version() -> str:
    """The version of the binary under test. The built-in arm is whatever that
    binary ships, so the number belongs in the result file: a Pi upgrade can move
    the baseline without this repository changing a line."""
    try:
        completed = subprocess.run(
            [PI_BIN, "--version"], capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return lines[-1] if lines else "unknown"


MODES = {
    "direct": {
        "desc": "all tools declared up front",
        "spec": "direct",
        "extensions": [BENCH_EXTENSION],
        "flags": [],
        "env": {},
    },
    "bm25": {
        "desc": "deferred + Pi's built-in BM25 tool_search",
        "spec": "deferred",
        "extensions": ["builtin:tool-search", BENCH_EXTENSION],
        # tool_search is registered inactive; activate it explicitly.
        "flags": ["--tools", "+tool_search"],
        "env": {},
    },
    "zvec": {
        "desc": "deferred + pi-tools-search (default local embedder: Bekko static INT8, 256-d)",
        "spec": "deferred",
        "extensions": [BENCH_EXTENSION, ZVEC_EXTENSION],
        # The extension activates tool_search itself on session_start.
        "flags": [],
        # Store root; `run_once` appends `worker<slot>`.
        "store": STORE_ROOT / "bekko",
        "env": {"PI_TOOLS_SEARCH_DIR": str(STORE_ROOT / "bekko")},
    },
    # Same extension, same query text, different dense side: the local
    # Qwen3-Embedding 0.6B (1024-d, q8). No API key, no round trip, no tool
    # description leaving the machine; its own store root, because local and
    # remote 1024-d vectors must not share a directory.
    "zveclocalqwen": {
        "desc": "deferred + zvec (local Qwen3-Embedding 0.6B q8, 0.70/0.15/0.15)",
        "spec": "deferred",
        "extensions": [BENCH_EXTENSION, ZVEC_EXTENSION],
        "flags": [],
        "store": STORE_ROOT / "qwen3-local",
        "env": {
            "EMBED_MODEL": "qwen3",
            "PI_TOOLS_SEARCH_DIR": str(STORE_ROOT / "qwen3-local"),
        },
    },
    # The dependency-free table: 34 MB of safetensors read straight out of the
    # file (`src/model2vec.ts`), no onnxruntime, no transformer, no key. Its own
    # store root because the vectors come from a different model.
    "zvecpotion": {
        "desc": "deferred + zvec (potion-code-16M static table, no native runtime)",
        "spec": "deferred",
        "extensions": [BENCH_EXTENSION, ZVEC_EXTENSION],
        "flags": [],
        "store": STORE_ROOT / "potion",
        "env": {
            "EMBED_MODEL": "potion",
            "PI_TOOLS_SEARCH_DIR": str(STORE_ROOT / "potion"),
        },
    },
    # `PI_TOOLS_SEARCH_EMBEDDER=bailian` swaps the dense side for qwen3.7-text-embedding,
    # which also brings the query instruction and the re-fitted 0.70/0.15/0.15
    # weights (see `src/backend.ts`). BAILIAN_API_KEY is inherited from the
    # parent shell. Separate store root so 1024-d remote vectors never share a
    # directory with the 256-d local ones.
    "zvecqwen": {
        "desc": "deferred + zvec (bailian qwen3.7-text-embedding, 0.70/0.15/0.15)",
        "spec": "deferred",
        "extensions": [BENCH_EXTENSION, ZVEC_EXTENSION],
        "flags": [],
        "store": STORE_ROOT / "qwen",
        "env": {
            "PI_TOOLS_SEARCH_EMBEDDER": "bailian",
            "PI_TOOLS_SEARCH_DIR": str(STORE_ROOT / "qwen"),
        },
    },
}


def load_json(path: Path):
    return json.loads(path.read_text())


# --------------------------------------------------------------------------
# case selection
# --------------------------------------------------------------------------
def pick_case(
    corpus: list[dict],
    queries: list[dict],
    n_tools: int,
    n_queries: int,
    seed: int,
    categories: set[str] | None = None,
):
    """N tools (every expected tool plus random distractors), one query per tool.

    BFCL contains a function literally named `tool_search`; Pi refuses to load
    an extension next to a duplicate tool name, so the fixture skips it.

    `n_tools <= 0` stages the whole corpus and `n_queries <= 0` runs every query
    of the selected categories in dataset order: that is the configuration that
    lines up with the offline retrieval bench, so an R@8 and an e2e
    `retrieval_hit` finally describe the same 1,710 questions. Sampling keeps the
    old behavior — shuffle, then one query per tool, so a 300-query run still
    covers 300 distinct tools.
    """
    corpus = [tool for tool in corpus if tool["id"] != "tool_search"]
    by_id = {tool["id"]: tool for tool in corpus}
    rng = random.Random(seed)
    candidates = [
        q
        for q in queries
        if (categories is None or q["category"] in categories)
        and len(q["expected"]) == 1
        and q["expected"][0] in by_id
    ]

    if n_queries <= 0 or n_queries >= len(candidates):
        chosen = list(candidates)
    else:
        rng.shuffle(candidates)
        chosen = []
        seen: set[str] = set()
        for query in candidates:
            tool_id = query["expected"][0]
            if tool_id in seen:
                continue
            seen.add(tool_id)
            chosen.append(query)
            if len(chosen) == n_queries:
                break
        if len(chosen) < n_queries:
            raise SystemExit(
                f"only {len(chosen)} single-tool queries available, asked for {n_queries}"
            )

    golds = {query["expected"][0] for query in chosen}
    if n_tools <= 0 or n_tools >= len(corpus):
        tools = list(corpus)
    else:
        if n_tools < len(golds):
            raise SystemExit(f"--tools {n_tools} cannot hold {len(golds)} expected tools")
        distractors = [tool for tool in corpus if tool["id"] not in golds]
        rng.shuffle(distractors)
        tools = [by_id[tool_id] for tool_id in sorted(golds)]
        tools += distractors[: n_tools - len(tools)]
    # Shuffle the whole set so the expected tools are not all at the front; a
    # ranker that leans on document order must not get a free pass.
    rng.shuffle(tools)
    return chosen, tools


def write_spec(kind: str, tools: list[dict]) -> Path:
    SPEC_DIR.mkdir(exist_ok=True)
    path = SPEC_DIR / f"spec-{kind}-{len(tools)}.json"
    payload = {
        "mode": kind,
        "tools": [
            {
                "name": tool["id"],
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters", {}),
            }
            for tool in tools
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False))
    return path


# --------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------
def parse_events(stdout: str) -> dict:
    events = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    messages: list[dict] = []
    for event in events:
        if isinstance(event.get("messages"), list):
            messages = event["messages"]

    # tool_search calls carry their own telemetry: the hits and the ranking time.
    call_args: dict[str, dict] = {}
    searches: list[dict] = []
    for event in events:
        kind = event.get("type")
        if kind == "tool_execution_start":
            call_args[event.get("toolCallId")] = event.get("args") or {}
        elif kind == "tool_execution_end" and event.get("toolName") == "tool_search":
            details = (event.get("result") or {}).get("details") or {}
            args = call_args.get(event.get("toolCallId")) or {}
            searches.append(
                {
                    "query": args.get("query"),
                    "limit": args.get("limit"),
                    "loaded": details.get("loaded") or [],
                    "backend": details.get("backend"),
                    # `durationMs` is the wall time of the call (includes the
                    # extension loading its embedder in a fresh process);
                    # `details.ms` is the rank itself, zvec only.
                    "rank_ms": details.get("ms"),
                    "ms": event.get("durationMs"),
                    "is_error": bool(event.get("isError")),
                }
            )

    tool_calls = [
        part.get("name")
        for message in messages
        if message.get("role") == "assistant"
        for part in message.get("content", [])
        if isinstance(part, dict) and part.get("type") == "toolCall"
    ]

    prompt_tokens = 0
    output_tokens = 0
    turns = 0
    model = None
    provider = None
    peak_prompt = 0
    for message in messages:
        usage = message.get("usage") or {}
        if not usage:
            continue
        turns += 1
        request_prompt = (
            int(usage.get("input", 0))
            + int(usage.get("cacheRead", 0))
            + int(usage.get("cacheWrite", 0))
        )
        prompt_tokens += request_prompt
        peak_prompt = max(peak_prompt, request_prompt)
        output_tokens += int(usage.get("output", 0))
        model = message.get("model") or model
        provider = message.get("provider") or provider

    loaded: list[str] = []
    for search in searches:
        for name in search["loaded"]:
            if name not in loaded:
                loaded.append(name)

    return {
        "tool_calls": tool_calls,
        "searches": searches,
        "loaded": loaded,
        "prompt_tokens": prompt_tokens,
        "peak_prompt_tokens": peak_prompt,
        "output_tokens": output_tokens,
        "turns": turns,
        "model": model,
        "provider": provider,
    }


def run_once(
    mode: str,
    spec: Path,
    prompt: str,
    slot: int = 0,
    timeout: int = TIMEOUT,
) -> dict:
    config = MODES[mode]
    command = list(BASE_COMMAND)
    for extension in config["extensions"]:
        command += ["-e", str(extension)]
    command += config["flags"]
    command += ["--mode", "json", "-p", prompt]

    env = dict(os.environ)
    env["PI_BENCH_SPEC"] = str(spec)
    env.update(config["env"])
    store = config.get("store")
    if store is not None:
        # One store per worker. Two `pi` processes opening the same zvec dir
        # race: the second `ZVecOpen` can fail, and the `rmSync` + rebuild that
        # follows then corrupts the RocksDB MANIFEST under the first one, which
        # silently degrades the arm to `bm25-fallback` (13/100 runs in the
        # 200x100 run did exactly that). Separate dirs let the arm fan out; the
        # slot pool in `main` keeps a dir to one process at a time, which the
        # directories alone do not.
        env["PI_TOOLS_SEARCH_DIR"] = str(store / f"worker{slot}")

    started = time.time()
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, env=env, cwd=str(HERE)
        )
        elapsed = time.time() - started
        return {
            "timed_out": False,
            "exit_code": completed.returncode,
            # Keep enough stderr to diagnose a startup failure (auth, model
            # catalog, extension load); one line is never enough.
            "stderr_tail": completed.stderr.strip().splitlines()[-20:] if completed.returncode else [],
            "seconds": round(elapsed, 2),
            **parse_events(completed.stdout),
        }
    except subprocess.TimeoutExpired:
        return {
            "timed_out": True,
            "exit_code": -1,
            "stderr_tail": [f"timeout after {timeout}s"],
            "seconds": round(time.time() - started, 2),
            "tool_calls": [],
            "searches": [],
            "loaded": [],
            "prompt_tokens": 0,
            "peak_prompt_tokens": 0,
            "output_tokens": 0,
            "turns": 0,
            "model": None,
            "provider": None,
        }


def evaluate(
    mode: str,
    query: dict,
    spec: Path,
    slot: int = 0,
    timeout: int = TIMEOUT,
) -> dict:
    """Run one (query, arm) pair, retrying a failed run once."""
    expected = query["expected"][0]
    # Identical across arms. The second sentence keeps the model from silently
    # answering from memory (which would make a deferred arm look broken for a
    # reason that has nothing to do with the ranker).
    prompt = (
        f"{query['query']}\n\n"
        "Call the single best tool for this request now. "
        "If that tool is not available, find it first."
    )
    attempts = 0
    while True:
        attempts += 1
        result = run_once(
            mode,
            spec,
            prompt,
            slot,
            timeout,
        )
        failed = result["timed_out"] or result["exit_code"] != 0
        if not failed or attempts >= 2:
            break

    calls = result["tool_calls"]
    searches = result["searches"]
    latencies = [s["ms"] for s in searches if isinstance(s.get("ms"), (int, float))]
    rank_latencies = [s["rank_ms"] for s in searches if isinstance(s.get("rank_ms"), (int, float))]
    row = {
        "query_id": query["id"],
        "category": query.get("category"),
        "expected": expected,
        "mode": mode,
        "tool_calls": calls,
        "hit": expected in calls,
        "retrieval_hit": expected in result["loaded"],
        "loaded": result["loaded"],
        "tool_search_calls": len(searches),
        "search_queries": [s["query"] for s in searches],
        "search_limits": [s["limit"] for s in searches],
        "backends": sorted({s["backend"] for s in searches if s.get("backend")}),
        "search_ms": round(sum(latencies), 2) if latencies else None,
        "search_rank_ms": round(sum(rank_latencies), 2) if rank_latencies else None,
        "loaded_count": len(result["loaded"]),
        "seconds": result["seconds"],
        "turns": result["turns"],
        "prompt_tokens": result["prompt_tokens"],
        "peak_prompt_tokens": result["peak_prompt_tokens"],
        "output_tokens": result["output_tokens"],
        "exit_code": result["exit_code"],
        "timed_out": result["timed_out"],
        "stderr_tail": result["stderr_tail"],
        "attempts": attempts,
        "model": result["model"],
        "provider": result["provider"],
    }
    status = "ok  " if row["hit"] else ("MISS" if not row["retrieval_hit"] else "PICK")
    note = "" if row["retrieval_hit"] else " (not loaded)"
    print(
        f"{status} {mode:7} {query['id']:12} expected={expected:34} "
        f"calls={calls} loaded={len(row['loaded'])}{note} "
        f"tokens={row['prompt_tokens']:6d} {row['seconds']:5.1f}s",
        flush=True,
    )
    return row


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * q
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def wilson(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    p = hits / total
    denominator = 1 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5)
    return ((centre - margin) / denominator, (centre + margin) / denominator)


def mulberry32(seed: int):
    state = seed & 0xFFFFFFFF

    def next_float() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = state
        t = (t ^ (t >> 15)) * (t | 1) & 0xFFFFFFFF
        t ^= (t + ((t ^ (t >> 7)) * (t | 61) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return next_float


def bootstrap_ci(values: list[float], seed: int = 20261024, iterations: int = 2000):
    if not values:
        return (0.0, 0.0)
    rng = mulberry32(seed)
    means = []
    count = len(values)
    for _ in range(iterations):
        total = 0.0
        for _ in range(count):
            total += values[int(rng() * count)]
        means.append(total / count)
    means.sort()
    return (percentile(means, 0.025), percentile(means, 0.975))


def summarize(rows: list[dict]) -> dict:
    count = len(rows)
    hits = sum(1 for row in rows if row["hit"])
    retrieved = sum(1 for row in rows if row["retrieval_hit"])
    latencies = sorted(
        row["search_ms"] / row["tool_search_calls"]
        for row in rows
        if row["tool_search_calls"] and row.get("search_ms") is not None
    )
    rank_latencies = sorted(
        row["search_rank_ms"] / row["tool_search_calls"]
        for row in rows
        if row["tool_search_calls"] and row.get("search_rank_ms") is not None
    )
    prompt_tokens = [row["prompt_tokens"] for row in rows]
    seconds = [row["seconds"] for row in rows]
    low, high = wilson(hits, count)
    ret_low, ret_high = wilson(retrieved, count)
    return {
        "queries": count,
        "accuracy": round(hits / count, 4) if count else 0.0,
        "accuracy_ci95": [round(low, 4), round(high, 4)],
        "retrieval_hit_rate": round(retrieved / count, 4) if count else 0.0,
        "retrieval_hit_ci95": [round(ret_low, 4), round(ret_high, 4)],
        "pick_accuracy_given_loaded": (
            round(
                sum(1 for row in rows if row["hit"]) / retrieved, 4
            )
            if retrieved
            else 0.0
        ),
        "tool_search_rate": round(sum(1 for row in rows if row["tool_search_calls"]) / count, 4)
        if count
        else 0.0,
        "mean_prompt_tokens": round(mean(prompt_tokens), 1),
        "median_prompt_tokens": round(percentile(sorted(prompt_tokens), 0.5), 1),
        "mean_loaded": round(mean([row["loaded_count"] for row in rows]), 2),
        "mean_turns": round(mean([row["turns"] for row in rows]), 2),
        "mean_seconds": round(mean(seconds), 2),
        "search_latency_ms": {
            "p50": round(percentile(latencies, 0.5), 1),
            "p95": round(percentile(latencies, 0.95), 1),
            "mean": round(mean(latencies), 1),
        },
        "rank_latency_ms": {
            "p50": round(percentile(rank_latencies, 0.5), 1),
            "p95": round(percentile(rank_latencies, 0.95), 1),
        },
        "errors": sum(1 for row in rows if row["exit_code"] != 0),
        "retries": sum(1 for row in rows if row["attempts"] > 1),
        "by_category": by_category(rows),
    }


def by_category(rows: list[dict]) -> dict:
    """Accuracy and retrieval per BFCL split — `simple` and `live_multiple` fail differently."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row.get("category") or "unknown", []).append(row)
    out = {}
    for name in sorted(groups):
        group = groups[name]
        got = sum(1 for row in group if row["hit"])
        retrieved = sum(1 for row in group if row["retrieval_hit"])
        out[name] = {
            "queries": len(group),
            "accuracy": round(got / len(group), 4),
            "retrieval_hit_rate": round(retrieved / len(group), 4),
        }
    return out


def paired(a_rows: list[dict], b_rows: list[dict], a_label: str, b_label: str) -> dict:
    """Paired comparison over the same queries: a minus b."""
    b_by_query = {row["query_id"]: row for row in b_rows}
    pairs = [(row, b_by_query[row["query_id"]]) for row in a_rows if row["query_id"] in b_by_query]
    if not pairs:
        return {}

    accuracy_diff = [
        (1.0 if a["hit"] else 0.0) - (1.0 if b["hit"] else 0.0) for a, b in pairs
    ]
    retrieval_diff = [
        (1.0 if a["retrieval_hit"] else 0.0) - (1.0 if b["retrieval_hit"] else 0.0)
        for a, b in pairs
    ]
    token_diff = [a["prompt_tokens"] - b["prompt_tokens"] for a, b in pairs]
    second_diff = [a["seconds"] - b["seconds"] for a, b in pairs]
    return {
        "comparison": f"{a_label} - {b_label}",
        "queries": len(pairs),
        "accuracy_delta": round(mean(accuracy_diff), 4),
        "accuracy_delta_ci95": [round(x, 4) for x in bootstrap_ci(accuracy_diff)],
        "accuracy_wins": sum(1 for d in accuracy_diff if d > 0),
        "accuracy_losses": sum(1 for d in accuracy_diff if d < 0),
        "retrieval_delta": round(mean(retrieval_diff), 4),
        "retrieval_delta_ci95": [round(x, 4) for x in bootstrap_ci(retrieval_diff)],
        "retrieval_wins": sum(1 for d in retrieval_diff if d > 0),
        "retrieval_losses": sum(1 for d in retrieval_diff if d < 0),
        "mean_prompt_token_delta": round(mean(token_diff), 1),
        "mean_seconds_delta": round(mean(second_diff), 2),
    }


def markdown_table(summary: dict, tools: int) -> str:
    baseline = summary.get("direct", {}).get("mean_prompt_tokens") or 0
    lines = [
        "",
        f"端到端（真实模型，{tools} 工具 × {summary.get('_queries', 0)} 题）",
        "",
        "| 配置 | 最终准确率 | 检索命中率 | 命中后选对 | 平均加载 | 平均 prompt token | 省 token | 平均耗时 | 检索墙钟 p50 | 扩展内 p50 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for mode, item in summary.items():
        if mode.startswith("_"):
            continue
        if mode == "direct":
            saved = "—"
            retrieval = "—"
            pick = "—"
            wall = "—"
            rank = "—"
        else:
            saving = 1 - item["mean_prompt_tokens"] / baseline if baseline else 0
            saved = f"{saving * 100:.1f}%"
            retrieval = f"{item['retrieval_hit_rate'] * 100:.1f}%"
            pick = f"{item['pick_accuracy_given_loaded'] * 100:.1f}%"
            wall = f"{item['search_latency_ms']['p50']:.1f}ms"
            rank = (
                f"{item['rank_latency_ms']['p50']:.1f}ms"
                if item["rank_latency_ms"]["p50"]
                else "—"
            )
        accuracy = (
            f"{item['accuracy'] * 100:.1f}% "
            f"[{item['accuracy_ci95'][0] * 100:.0f}-{item['accuracy_ci95'][1] * 100:.0f}]"
        )
        lines.append(
            f"| {mode} | {accuracy} | {retrieval} | {pick} | {item['mean_loaded']:.1f} | "
            f"{item['mean_prompt_tokens']:.0f} | {saved} | {item['mean_seconds']:.1f}s | "
            f"{wall} | {rank} |"
        )
    lines.append("")
    categories = sorted(
        {
            name
            for mode, item in summary.items()
            if not mode.startswith("_")
            for name in item.get("by_category", {})
        }
    )
    if len(categories) > 1:
        lines.append("按 BFCL 子集拆开（准确率 / 检索命中率）")
        lines.append("")
        lines.append(f"| 配置 | {' | '.join(categories)} |")
        lines.append(f"| --- | {' | '.join('---' for _ in categories)} |")
        for mode, item in summary.items():
            if mode.startswith("_"):
                continue
            cells = []
            for name in categories:
                slice_ = item.get("by_category", {}).get(name)
                cells.append(
                    f"{slice_['accuracy'] * 100:.1f}% / {slice_['retrieval_hit_rate'] * 100:.1f}%"
                    if slice_
                    else "—"
                )
            lines.append(f"| {mode} | {' | '.join(cells)} |")
        lines.append("")
    lines.append(
        "准确率区间为 Wilson 95% 置信区间；tokens 为整场会话累加的多轮 prompt；"
        "“扩展内”是 tool_search 自己报的耗时（含新建进程时加载 embedding 模型）。"
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def count_or_all(value: str) -> int:
    """`--tools all` / `--queries all` mean "no cap"; `pick_case` reads 0 that way."""
    text = str(value).strip().lower()
    if text == "all":
        return 0
    try:
        number = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer or 'all', got {value!r}")
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer or 'all'")
    return number


def append_row(path: Path, row: dict) -> None:
    """Append one finished row, so an interrupted arm resumes instead of restarting."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tools", type=count_or_all, default=DEFAULT_TOOLS)
    parser.add_argument("--queries", type=count_or_all, default=DEFAULT_QUERIES)
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    parser.add_argument(
        "--timeout",
        type=int,
        default=TIMEOUT,
        help=(
            "seconds per session. 300 is right for a warm store; the row that "
            "builds a 0.6B local index over 1,093 tools needs an hour"
        ),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--categories",
        default="simple",
        help=(
            "comma separated BFCL categories, or 'all'. Defaults to simple, the "
            "single-tool split; pass 'all' to line up with run_retrieval.ts "
            "(1,710 queries: simple 400, live_simple 258, live_multiple 1,052)"
        ),
    )
    parser.add_argument(
        "--modes",
        default="direct,bm25,zvec",
        help=f"comma separated, any of: {','.join(MODES)}",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help=(
            "build each selected arm's store and exit without running the batch. "
            "Every row then starts against a warm index, so the batch can use a "
            "short --timeout while this call owns the long one (a 0.6B local "
            "build over 1,093 tools needs ~400 s, pass --timeout 3600). Pass the "
            "same --tools/--queries/--categories as the batch: the corpus is part "
            "of the store signature, a different selection rebuilds."
        ),
    )
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep rows already present in --out and run only the missing (query, mode) pairs",
    )
    parser.add_argument(
        "--redo",
        default="",
        help="modes whose existing rows must be thrown away on --resume",
    )
    parser.add_argument(
        "--only",
        default="",
        help=(
            "comma separated query ids: re-run only these pairs and keep every "
            "other row in --out. Used to repair a handful of rows (a ranker "
            "that fell back to BM25, a model that never called tool_search) "
            "without paying for the whole arm again"
        ),
    )
    args = parser.parse_args()

    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    unknown = [mode for mode in modes if mode not in MODES]
    if unknown:
        raise SystemExit(f"unknown modes: {unknown}")

    corpus = load_json(CORPUS)
    queries = load_json(QUERIES)
    wanted_categories = None if args.categories.strip().lower() == "all" else {
        name.strip() for name in args.categories.split(",") if name.strip()
    }
    chosen, tools = pick_case(
        corpus, queries, args.tools, args.queries, args.seed, wanted_categories
    )
    # `wanted` is what the result file is allowed to keep; `chosen` is what this
    # invocation actually runs. --only narrows the second without touching the
    # first, so the other 1,700 rows survive the repair run.
    wanted = {query["id"] for query in chosen}
    only = {query_id.strip() for query_id in args.only.split(",") if query_id.strip()}
    if only:
        missing = only - wanted
        if missing:
            raise SystemExit(f"--only ids not in this case: {sorted(missing)}")
        chosen = [query for query in chosen if query["id"] in only]
    specs = {kind: write_spec(kind, tools) for kind in ("direct", "deferred")}
    labels = "all" if wanted_categories is None else ",".join(sorted(wanted_categories))
    version = pi_version()
    print(
        f"{len(tools)} tools, {len(chosen)} queries ({labels}), modes={modes}, "
        f"jobs={args.jobs}, pi={version}, specs={[str(path.name) for path in specs.values()]}",
        flush=True,
    )

    rows: list[dict] = []
    done: set[tuple[str, str]] = set()
    existing: dict = {}
    redo = {mode.strip() for mode in args.redo.split(",") if mode.strip()}
    if args.resume and Path(args.out).exists():
        existing = json.loads(Path(args.out).read_text())
        for row in existing.get("rows", []):
            # Keep every mode the file already has, not just the ones this
            # invocation runs: the point of --resume is to fold a re-run of one
            # arm back into the same table.
            if row["mode"] in redo or row["mode"] not in MODES:
                continue
            # --only names pairs to replace, not queries to forget: the other
            # arm's rows for the same query must survive the repair run.
            if row["mode"] in modes and row["query_id"] in only:
                continue
            if row["query_id"] not in wanted:
                continue
            rows.append(row)
            done.add((row["query_id"], row["mode"]))
        print(f"resuming with {len(rows)} existing rows, redo={sorted(redo)}", flush=True)

    # Rows land here the moment they finish, not at the end of the arm: 1,710
    # queries is an 8-hour job on the serial arms, and losing it to a crash at
    # row 1,600 is a tax, not a measurement.
    partial = Path(str(args.out) + ".partial.jsonl")
    if partial.exists():
        recovered = 0
        for line in partial.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["query_id"], row["mode"])
            if row["mode"] in redo or row["mode"] not in MODES:
                continue
            if row["mode"] in modes and row["query_id"] in only:
                continue
            if row["query_id"] not in wanted or key in done:
                continue
            rows.append(row)
            done.add(key)
            recovered += 1
        if recovered:
            print(f"recovered {recovered} rows from {partial.name}", flush=True)

    started = time.time()

    # The first run of every arm goes alone: it warms the model connection and,
    # for the zvec arm, builds the index that the other workers then copy.
    prepared: list[str] = []
    for mode in modes:
        if (chosen[0]["id"], mode) in done:
            continue
        if args.prepare_only and MODES[mode].get("store") is None:
            continue
        row = evaluate(mode, chosen[0], specs[MODES[mode]["spec"]], 0, args.timeout)
        done.add((chosen[0]["id"], mode))
        if args.prepare_only:
            # Record nothing: the row exists to build the store, and paying it
            # again in the batch (now against the cache) is one row, not 1,710.
            prepared.append(mode)
            continue
        rows.append(row)
        append_row(partial, row)

    if args.prepare_only:
        for mode in prepared:
            store = MODES[mode]["store"] / "worker0"
            state = "ready" if store.exists() else "MISSING (the build failed)"
            print(f"{mode}: {store} {state}", flush=True)
        print("prepare-only: nothing recorded; run again without it to fan out", flush=True)
        return 0

    todo = [
        (mode, query)
        for query in chosen[1:]
        for mode in modes
        if (query["id"], mode) not in done
    ]
    for mode in modes:
        store = MODES[mode].get("store")
        if store is None or not any(mode == m for m, _ in todo):
            continue
        # The warm-up above built `worker0`. Give every other worker its own
        # copy so no two processes ever open the same store; rebuilding in each
        # worker would instead pay the embedding cost `jobs` times at once.
        base = store / "worker0"
        if not base.exists():
            # Resumed over a fresh machine: build once before fanning out. This
            # is the row that pays for the index — for a 0.6B local embedder
            # over 1,093 tools that is tens of minutes, hence --timeout.
            print(f"building the shared {mode} store (one serial run)", flush=True)
            evaluate(mode, chosen[0], specs[MODES[mode]["spec"]], 0, args.timeout)
        if not base.exists():
            # The build failed (OOM, missing model, ...). Fanning out would
            # just copy nothing and take the whole run down with it.
            print(f"{mode} store was not built; running every worker cold", flush=True)
            continue
        for slot in range(1, max(args.jobs, 1)):
            target = store / f"worker{slot}"
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(base, target)
        print(f"replicated {mode} store to {args.jobs} worker dirs", flush=True)

    if todo:
        # `index % jobs` only spreads rows evenly; it cannot stop row 17 from
        # starting while row 5 still holds the same directory. When two
        # sessions shared one, the second `ZVecOpen` failed and the extension
        # fell through to `rmSync` + a full rebuild — 218 of the 1,710 rows in
        # the 1,093-tool run paid 34-47 s for exactly that. A slot pool hands a
        # directory to one process at a time and still keeps `jobs` rows in
        # flight.
        slots: queue.Queue = queue.Queue()
        for slot in range(max(args.jobs, 1)):
            slots.put(slot)

        def run_in_slot(mode: str, query: dict) -> dict:
            slot = slots.get()
            try:
                return evaluate(
                    mode,
                    query,
                    specs[MODES[mode]["spec"]],
                    slot,
                    args.timeout,
                )
            finally:
                slots.put(slot)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(run_in_slot, mode, query) for mode, query in todo]
            for index, future in enumerate(futures, start=1):
                row = future.result()
                rows.append(row)
                append_row(partial, row)
                if index % 10 == 0:
                    print(f"  ... {index}/{len(todo)} runs", flush=True)

    elapsed = time.time() - started
    # Resumed rows can cover modes this invocation did not run, so summarize
    # whatever the result file actually contains.
    present = [mode for mode in MODES if any(row["mode"] == mode for row in rows)]
    summary: dict = {"_queries": len(chosen)}
    for mode in present:
        summary[mode] = summarize([row for row in rows if row["mode"] == mode])

    if "direct" in summary:
        baseline = summary["direct"]["mean_prompt_tokens"]
        for mode in present:
            if mode == "direct" or not baseline:
                continue
            item = summary[mode]
            item["token_saving_vs_direct"] = round(
                1 - item["mean_prompt_tokens"] / baseline, 4
            )
            item["token_saving_vs_direct_pct"] = f"{item['token_saving_vs_direct']:+.1%}"

    comparisons = {}
    for left in [mode for mode in present if mode != "bm25"]:
        if "bm25" not in summary:
            continue
        comparisons[f"{left}_minus_bm25"] = paired(
            [row for row in rows if row["mode"] == left],
            [row for row in rows if row["mode"] == "bm25"],
            left,
            "bm25",
        )
    if "zvec" in summary and "zvecqwen" in summary:
        comparisons["zvecqwen_minus_zvec"] = paired(
            [row for row in rows if row["mode"] == "zvecqwen"],
            [row for row in rows if row["mode"] == "zvec"],
            "zvecqwen",
            "zvec",
        )
    # potion against the shipped default: same width, same static-table shape,
    # one with a native runtime and one without — the only pair that prices the
    # runtime itself rather than the model.
    if "zvec" in summary and "zvecpotion" in summary:
        comparisons["zvecpotion_minus_zvec"] = paired(
            [row for row in rows if row["mode"] == "zvecpotion"],
            [row for row in rows if row["mode"] == "zvec"],
            "zvecpotion",
            "zvec",
        )
    if "bm25" in summary and "direct" in summary:
        comparisons["bm25_minus_direct"] = paired(
            [row for row in rows if row["mode"] == "bm25"],
            [row for row in rows if row["mode"] == "direct"],
            "bm25",
            "direct",
        )
    if "zvec" in summary and "direct" in summary:
        comparisons["zvec_minus_direct"] = paired(
            [row for row in rows if row["mode"] == "zvec"],
            [row for row in rows if row["mode"] == "direct"],
            "zvec",
            "direct",
        )

    model = next((row.get("model") for row in rows if row.get("model")), None)
    provider = next((row.get("provider") for row in rows if row.get("provider")), None)
    # Rows can come from several invocations at different --jobs (that is what
    # --resume is for), so carry the per-arm value forward instead of claiming
    # the current flag applied to everything.
    jobs_by_mode = dict(existing.get("meta", {}).get("jobs_by_mode") or {}) if existing else {}
    # A --only repair runs a handful of rows at whatever concurrency is safe for
    # a few; it must not relabel the arm it is patching.
    if not only:
        for mode, _ in todo:
            jobs_by_mode[mode] = args.jobs
    payload = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": model or os.environ.get("PI_BENCH_MODEL", "pi default"),
            "provider": provider,
            "tools": len(tools),
            # Distinct ids actually in the file, not this invocation's slice: a
            # --only repair runs six queries and does not shrink the dataset.
            "queries": len({row["query_id"] for row in rows}),
            "pi_version": version,
            "category": labels,
            "modes": present,
            "seed": args.seed,
            # The arms can run at different concurrency (--resume is how this
            # file grew); jobs_by_mode is the per-arm truth, this is the ceiling.
            "jobs": max((jobs_by_mode.get(mode, args.jobs) for mode in present), default=args.jobs),
            "jobs_by_mode": {mode: jobs_by_mode.get(mode, args.jobs) for mode in present},
            "tool_ids": [tool["id"] for tool in tools],
            "specs": {kind: str(path) for kind, path in specs.items()},
            "pi_command": " ".join(BASE_COMMAND),
            # A --resume with nothing left to run still rewrites this file;
            # keep the wall clock that actually produced the rows.
            "wall_seconds": round(elapsed, 1)
            if todo
            else (existing or {}).get("meta", {}).get("wall_seconds", round(elapsed, 1)),
        },
        "summary": summary,
        "comparisons": comparisons,
        "rows": sorted(rows, key=lambda row: (row["query_id"], row["mode"])),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    # The rows are in the payload now; the lost-work log has done its job.
    partial.unlink(missing_ok=True)

    table = markdown_table({key: value for key, value in summary.items()}, len(tools))
    print(table)
    print("\n配对对比（同一批题，bootstrap 2000 次）")
    for key, item in comparisons.items():
        if not item:
            continue
        print(
            f"{key:20} 准确率 {item['accuracy_delta'] * 100:+.1f}pp "
            f"[{item['accuracy_delta_ci95'][0] * 100:+.1f},{item['accuracy_delta_ci95'][1] * 100:+.1f}] "
            f"W/L {item['accuracy_wins']}/{item['accuracy_losses']} | "
            f"检索 {item['retrieval_delta'] * 100:+.1f}pp "
            f"[{item['retrieval_delta_ci95'][0] * 100:+.1f},{item['retrieval_delta_ci95'][1] * 100:+.1f}] "
            f"W/L {item['retrieval_wins']}/{item['retrieval_losses']} | "
            f"tokens {item['mean_prompt_token_delta']:+.0f} | "
            f"耗时 {item['mean_seconds_delta']:+.1f}s"
        )
    print(f"\n墙钟 {elapsed:.0f}s · model={model} provider={provider}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
