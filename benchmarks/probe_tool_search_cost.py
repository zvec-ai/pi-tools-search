#!/usr/bin/env python3
"""Decompose the 855 tokens a deferred session pays for its single tool_search.

`prompt_tokens(0 tools) = 465` is the floor: Pi's system prompt plus the user
message. Everything above it comes from declaring one tool. By varying one field
of that declaration at a time we can say which part costs what:

    floor                     465
    + fixed block for tools   239   (preamble + chat-template wrapper, paid once)
    + per extra tool           44   (every additional tool adds this much shell)
    + description              75   (the "# Tool discovery" paragraph)
    + parameter schema         63   (query / limit)
    + promptSnippet            13   (one line injected into the system prompt)
    =                         855   (measured end to end on the real extension)

Usage: python3 benchmarks/probe_tool_search_cost.py
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXTENSION = HERE / "bench_extension.ts"
SPEC_DIR = HERE / ".e2e"

DESCRIPTION = (
    "# Tool discovery\n\n"
    "Searches over deferred tool metadata with hybrid semantic + lexical retrieval "
    "and exposes matching tools for the next model call.\n\n"
    "Some of the tools, such as tools of MCP servers, may not have been provided to you "
    "upfront, and you should use this tool (`tool_search`) to search for the required "
    "tools. For MCP tool discovery, always use `tool_search`."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "What the tool should do, in natural language. Phrase it as a task, not as a keyword list.",
        },
        "limit": {"type": "number", "description": "Maximum number of tools to load (default 8)"},
    },
    "required": ["query"],
    "additionalProperties": False,
}
EMPTY = {"type": "object", "properties": {}}

CASES = {
    "no tools (floor)": [],
    "tool_search verbatim": [{"name": "tool_search", "description": DESCRIPTION, "parameters": SCHEMA}],
    "same, no description": [{"name": "tool_search", "description": "", "parameters": SCHEMA}],
    "same, empty schema": [{"name": "tool_search", "description": DESCRIPTION, "parameters": EMPTY}],
    "empty tool ×1": [{"name": "tool_search", "description": "", "parameters": EMPTY}],
    "empty tool ×2": [
        {"name": "tool_search", "description": "", "parameters": EMPTY},
        {"name": "get_weather_now", "description": "", "parameters": EMPTY},
    ],
    "empty tool ×3": [
        {"name": "tool_search", "description": "", "parameters": EMPTY},
        {"name": "get_weather_now", "description": "", "parameters": EMPTY},
        {"name": "send_mail_to", "description": "", "parameters": EMPTY},
    ],
}


def measure(tools: list[dict]) -> int:
    SPEC_DIR.mkdir(exist_ok=True)
    spec = SPEC_DIR / "probe.json"
    spec.write_text(json.dumps({"mode": "direct", "tools": tools}, ensure_ascii=False))
    completed = subprocess.run(
        [
            "pi", "--no-session", "--no-builtin-tools", "--no-skills", "--no-context-files",
            "--no-mcp", "--no-extensions", "-e", str(EXTENSION),
            "--mode", "json", "-p", "Reply with exactly: ok",
        ],
        capture_output=True,
        text=True,
        timeout=240,
        env={**os.environ, "PI_BENCH_SPEC": str(spec)},
        cwd=str(HERE),
    )
    messages = []
    for line in completed.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event.get("messages"), list):
                messages = event["messages"]
    usage = next((m.get("usage") for m in messages if m.get("role") == "assistant"), None) or {}
    return int(usage.get("input", 0)) + int(usage.get("cacheRead", 0)) + int(usage.get("cacheWrite", 0))


def main() -> None:
    results = {label: measure(tools) for label, tools in CASES.items()}
    floor = results["no tools (floor)"]
    print(f"{'case':24} {'prompt':>7} {'delta vs floor':>15}")
    for label, tokens in results.items():
        print(f"{label:24} {tokens:7d} {tokens - floor:15d}")
    print()
    print(f"fixed tools block   : {results['empty tool ×1'] - floor:>4} tokens")
    print(f"each extra tool     : {results['empty tool ×2'] - results['empty tool ×1']:>4} tokens")
    print(f"description text    : {results['tool_search verbatim'] - results['same, no description']:>4} tokens")
    print(f"parameter schema    : {results['tool_search verbatim'] - results['same, empty schema']:>4} tokens")


if __name__ == "__main__":
    main()
