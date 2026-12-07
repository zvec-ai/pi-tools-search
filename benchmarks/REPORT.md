# Benchmark Report

This report measures **`pi-tools-search`**, a [Pi](https://github.com/earendil-works/pi)
extension that replaces Pi's built-in `tool_search`, against that built-in
baseline — **the Pi that is installed**, imported rather than re-implemented. The
built-in `tool_search` ranks deferred tool metadata with Okapi BM25; this
extension keeps the exact same tool contract and ranks with a hybrid retriever
(dense embeddings + zvec's native BM25 full-text index) stored in
[zvec](https://github.com/alibaba/zvec).

The question is deliberately narrow: **given the same candidate tools and the
same tool metadata, does the ranker behind `tool_search` put the right tool in
front of the model more often, at what latency, and how many tokens does the
whole strategy save?**

Every number below comes from the JSON files in `benchmarks/results/` and can be
reproduced with the commands in [Reproduce](#reproduce).

> [!NOTE]
> Retrieval quality is measured on English BFCL v3 queries. The multilingual
> capability (Chinese and other non-Latin queries matching English tool
> descriptions) is a structural property of the tokenizer and the embedding
> model, not something this English-only benchmark quantifies. See
> [Limitations](#limitations).

## TL;DR

| | Installed Pi built-in BM25 | pi-tools-search (one dense view) | Delta |
|---|---|---|---|
| Recall@1 (1,094 tools) | 52.4% | **60.8%** | **+8.36pp [+6.14, +10.70]** |
| Recall@4 | 74.5% | **84.0%** | **+9.47pp [+7.66, +11.17]** |
| Recall@8 | 81.5% | **91.0%** | **+9.47pp [+7.84, +11.05]** |
| MRR@8 | 0.6256 | **0.7150** | +0.0895 |
| Prompt tokens / turn (200 tools) | 34,190 | **855** | **−97.5%** |
| Prompt tokens / turn (40 tools) | 6,925 | **855** | **−87.6%** |
| Whole-session tokens (40 tools, mean of 12) | 14,198 | **5,047** | **−64.5%** |
| Search latency at 1,094 tools, p50 / p95 (§6, both rankers imported) | 20.8 / 44.3 ms | **12.3 / 22.9 ms** | p50 1.7×; the second dense view adds nothing measurable |

The retrieval rows are the **single-view** configuration that every ablation in
this report was measured on: Pi's document on the dense channel, dense 0.5 +
zvec BM25 0.5, over a 64-candidate pool per channel. The pool is worth +1.5pp R@8
and +1.7pp R@1 over the previous `limit * 2` = 16; past 64 the curve is flat (§5).

**v3 adds a second dense field.** Every retrieval table below is measured on the
384-d MiniLM table, so that the ranker is the only variable; the shipped default
put the same shape on a 256-d Bekko table (§5.5, 61.5 / 83.7 / 90.8). The second
field is a property-name view of the same tools — Pi's document on both channels,
plus dense_full 0.20 / dense_names 0.40 / FTS 0.40 — which scores **62.8 / 85.7 /
91.5, MRR 0.7315**: **+10.41 / +11.17 / +9.94pp** against Pi
[+8.30,+12.69] / [+9.30,+12.98] / [+8.25,+11.58], and **+2.05 / +1.70 / +0.47pp**
against the single-view column above ([+0.88,+3.27] / [+0.58,+2.81] /
[−0.24,+1.17]). It costs one more 384-d vector per tool (+0.8 MB on disk, 1.11×),
a 13% longer build, and nothing measurable at query time (§6). Every other
table here keeps measuring the single view, which is one setting away
(`PI_TOOLS_SEARCH_NAME_VIEW=0`) and reproduces those numbers exactly — read "the shipped
configuration" below as "the single-view configuration, still selectable".

**A stronger embedder buys more than anything else measured here — as an opt-in
backend, off by default.** Swapping the local 384-d MiniLM for Bailian's
`qwen3.7-text-embedding` (1024-d, task sentence on the query, weights re-fit to
0.70/0.15/0.15) scores **74.8 / 93.5 / 97.1, MRR 0.8348** — **+11.99 / +7.78 /
+5.67pp** over v3 with MRR +0.1033 (paired 95% CI [+9.94,+14.09] /
[+6.37,+9.24] / [+4.50,+6.90]). The price is one HTTP round trip per query (121 ms
p50), an API key, and tool descriptions leaving the machine, so
`PI_TOOLS_SEARCH_EMBEDDER=bailian` opts in and everything else in this report stays local
(§5.3–§5.4).

**The same ranker runs on five local models; the default is the 256-d Bekko
table.** §5.5 measures the model registry rather than the vendor API: on identical
documents, pool and queries, `EMBED_MODEL=gemma` scores 65.6 / 88.4 / 93.4 and
`EMBED_MODEL=qwen3` 67.4 / 89.5 / 95.0 — several pp over the 384-d MiniLM that
used to be the default, with CIs clear of zero — for 336 MB and 629 MB of
download and ~5× the per-query latency. The two static 256-d models are the
opposite trade: `EMBED_MODEL=potion` is 34 MB of weights and a 1 s build (89×
faster) at 2.6 ms per query, and `bekko` — the default — is 57 MB of INT8 ONNX at
3.7 ms; both pay ~2pp of R@4 and nothing measurable at R@1 or R@8 (62.8 → 61.5,
85.7 → 83.7, 91.5 → 90.8) for an eighth of the download. `EMBED_MODEL=minilm`
keeps the old default for the last 1.93pp of R@4; Gemma is 151 MB smaller than it
but 5.6× slower per query.

The tokenizer behind those numbers is zvec's `standard` analyzer, the default of
the four zvec offers. An ngram(4–4) index scores 2.4pp higher R@1 at pool 16 and
1.9pp higher at the shipped pool (R@8 flat both times) on this English benchmark,
but it returns nothing for Chinese queries shorter than four characters, so it is
an option rather than the default (§5).

In five sentences:

1. **Token savings are the largest effect, and they grow with the tool count.**
   Declaring 40 tools costs 6,925 prompt tokens per turn; deferred loading with
   `tool_search` costs 855 (390 of which is `tool_search`'s own schema). At 200
   tools it is 34,190 vs 855 (−97.5%). Extrapolating at the measured slope of
   169.2 tokens/tool, declaring all 1,094 BFCL tools would cost **185,787
   tokens/turn** — more than most context windows hold. That is not a saving, it
   is the difference between usable and unusable.
2. **The gain is now visible at every k.** Recall@1 +8.4pp, Recall@4 +9.5pp,
   Recall@8 +9.5pp, all significant under a paired test (R@8: wins 190 /
   losses 28 / ties 1492). `tool_search` declares its top-8 to the model in one
   call, so the @4/@8 gain is the one that changes what the model can pick from.
3. **Accuracy does not drop — at scale it rises.** Over 12 questions the arms
   tie (12/12, 11/12), which is all n=12 can resolve. Over the whole 1,710-question
   set at 1,093 tools (§7, one Pi 1.5.0 binary, all five arms ranking the model's
   own `tool_search` query — the only text the built-in BM25 can rank) the default
   Bekko arm picks the right tool **81.9%** of the time against BM25's 75.2%:
   **+6.7pp** [+5.0, +8.4] (173 wins / 59 losses) of accuracy and **+7.7pp** of
   retrieval hit (93.5% against 85.8%), with no API key, no round trip and no tool
   description leaving the machine. The dependency-free `potion-code 16M` table —
   same 256-d static shape, no `onnxruntime-node` installed at all — reaches 81.3%,
   0.6pp under the default and inside the noise [−1.9, +0.7], so the 307.6 MB runtime
   buys the vocabulary (potion's table is English-only), not the score. Local Qwen3
   0.6B reaches 82.3% and the remote `qwen3.7-text-embedding` 82.8%, but the last
   0.9pp between the default and the endpoint is inside the noise while its
   +4.1pp of retrieval is not (§7).
4. **The round trip is the price of the fallback.** Nothing retrieves before the
   first request, so every turn that needs a tool pays one `tool_search` call —
   that is the 8.0 s → 13.6 s in §7. Dropping the call means guessing the tool
   before the model has said anything, and a wrong guess has no way back: a tool
   it cannot name is one it cannot search for.
5. **It is not "faster everywhere".** On small corpora (≤200 tools) the
   pure-JS BM25 search is faster (0.34–3.61 ms vs 8.6–12.2 ms); zvec overtakes
   it around ~400–500 tools and is ~1.7× faster at 1,094 (12.3 ms vs 20.8 ms).
   Both are within ~45 ms and negligible next to a model call (seconds). Latency
   is not the reason to pick this extension.

## 1. Token savings

Three measurements must be kept apart, or the numbers appear to contradict each
other.

### 1.1 Per-turn declaration cost (measured: single-turn session, no tool call)

A one-line session separates "declaring tools" from "the conversation itself":
`prompt_tokens(N tools) − prompt_tokens(0 tools)` is the cost of declaring tools.

| Tools | Declare all (direct) | deferred + `tool_search` | Saved / turn | Saved % |
|---|---|---|---|---|
| 0 (baseline: system prompt + user message) | 465 | 465 | — | — |
| 40 | 6,925 | **855** | 6,070 | **87.6%** |
| 100 | 18,366 | **855** | 17,511 | **95.3%** |
| 200 | 34,190 | **855** | 33,335 | **97.5%** |
| 400 | 68,344 | **855** | 67,489 | **98.8%** |
| 1,094 (linear extrapolation) | ~185,787 | **855** | ~184,932 | **−99.5%** |

> "Tools" here is the size of the tool pool fed into **one** session, not the
> total evaluated. Each point is an independent single-turn session over the
> first N of 1,093 tools (1,094 minus `tool_search`, see
> [Real bugs found](#real-bugs-found-and-fixed-during-benchmarking)), shuffled
> with seed 20261023, so 40 ⊂ 100 ⊂ 200 ⊂ 400 are nested prefixes. For a given
> N, direct and deferred use the same tools; only the spec's `mode` field
> differs. The full 1,094 is used only for the extrapolation (±1 tool ≈ 169
> tokens) and the retrieval evaluation in §5.

- **The deferred side is a constant 855**, independent of tool count: the 465
  session floor + 390 for `tool_search`'s own declaration (239 tool-block
  preamble + 75 description + 63 parameter schema + 13 promptSnippet; per-field
  measurements in §1.4).
- The direct side has slope **169.2 tokens/tool** (intercept 183.5, linear fit
  over the four measured points). About 44 of each tool is empty-shell overhead;
  the rest is description and schema. BFCL function descriptions are long; real
  MCP tools typically run 80–150 tokens each, so the saving is somewhat smaller
  — but still linear growth vs a constant.

### 1.2 Whole session (real task, 40 tools × 12 questions)

| Config | Requests / question | Whole-session tokens (mean) | Mean / request | Accuracy |
|---|---|---|---|---|
| A: declare all 40 tools | 2 | 14,198 | 7,099 | 12/12 |
| B: 40 tools deferred + `tool_search` | 3 | **5,047** | **1,682** | 11/12 (12/12 previous run) |

> The token column is the **mean of each question's whole-session total**, not
> the sum over 12 questions. One question's "whole session" is the sum of every
> request's tokens from prompt to final answer: 2 requests for A, and however
> many searches the model makes for B. Summed over 12 questions: A 170,379 /
> B 60,560.

**B is 64.5% cheaper than A; per request, 76.3% cheaper.**

Why not the 87.6% of §1.1? Because B adds a round trip, and turns 2 and 3 re-send
the 8 loaded tool schemas plus a growing transcript. §1.1 measures "fixed
per-turn declaration waste"; §1.2 measures "the real bill". Both are correct;
they answer different questions.

#### Per-request bill for one question (`simple_209`, 40 tools)

Read from the `usage` field of each assistant message in the `pi --mode json`
event stream:

| Request | What this turn newly carries | direct | deferred |
|---|---|---|---|
| #1 | system prompt + user question + tool declarations | 7,056 (40 tools) | **878** (`tool_search` only) |
| #2 | + previous turn's tool_call / tool result | 7,152 | **2,550** (brings back 8 tool declarations) |
| #3 | + tool execution result → final answer | — (#2 is the final answer) | 2,628 |
| Total | | 14,208 | **6,056** |

The saving and the spending reconcile:

- #1 saves **6,178**: 40 schemas are simply not in the request.
- #2 saves **4,602**: only 8 come back (~1,350 tokens), not 40.
- deferred pays an extra #3 (2,628), compressing the net gain from ~10.8k to
  **8.2k (−57%)**.

That is the whole story of "−87.6% (single-turn declaration) → −64.5%
(whole session)": 8 schemas + one extra round trip.

#### What `tool_search` actually returns

It returns a confirmation line, not schemas dumped into the conversation:

```
Loaded 8 tools. They are available from your next call:
- public_library_find_nearby: Locate the nearest public library...
- ...
```

About 150 tokens. The real schemas are attached to the **next request's `tools`
field** by `pi.setActiveTools()` — identical to how direct mode declares them.
The only difference is that this request declares 8, not 40 / 1,094.

### 1.3 What it adds up to

| Scenario | Saved / turn | Cumulative over 1,000 turns |
|---|---|---|
| 40 tools | 6,070 | ~6.1M tokens |
| 200 tools | 33,335 | ~33.3M tokens |
| 1,094 tools | 184,932 (extrapolated) | ~185M tokens |

### 1.4 Where the 855 tokens go (per-field measurement)

`probe_tool_search_cost.py` deletes `tool_search`'s declaration field by field
and re-measures:

| Component | Tokens | Note |
|---|---|---|
| System prompt + user message | 465 | Floor every session pays, even with no tools |
| Declaring the first tool | 239 | Tool-block preamble (≈195: the chat template's tool section + call-format instructions) + this tool's 44-token shell |
| `tool_search` description | 75 | The `# Tool discovery` block |
| Parameter schema (query / limit) | 63 | Two fields and their descriptions |
| `promptSnippet` | 13 | One line injected into the system prompt |
| **Total** | **855** | Matches the measured deferred session exactly (465+239+75+63+13) |

A general constant falls out: **each additional declared tool costs +44 tokens of
shell** (name + JSON wrapper). BFCL tools average 169 tokens each — 44 of shell
+ ~125 of description and schema.

Break-even: `tool_search` costs 390 total (239+75+63+13). At BFCL's 169
tokens/tool average, the **3rd** tool already pays for it; even with empty
descriptions (44-token shells only), it takes just **9**.

## 2. Subject and baseline

| | Subject | Baseline |
|---|---|---|
| Implementation | This repository (`src/`) | The **installed** Pi — `node_modules/@earendil-works/pi-coding-agent/dist/extensions/tool-search/tool.js` (1.5.0), imported: its `Bm25Ranker` *and* its `createToolSearchDocument` |
| Retrieval stack | Multilingual MiniLM dense (384-d) + zvec FTS (BM25, `standard` tokenizer + stemmer) over the same text, min-max weighted 0.5/0.5 fusion, stored in zvec 0.8 | Okapi BM25, k1=1.2, b=0.75, stems + stopwords |
| Contract | `exposure: model-only`, `reachesTools: "all"`, `defaultActive: false`, identical `promptSnippet` | Same |

The ranker is the only thing that differs in kind. The two also differ in *where
the tool name lives*: Pi's ranker reads it from a separate field and weights it
3× (namespace 0.5×), while zvec's FTS index scores a single text field and
keeps the name inside it. §4 shows that this is the only difference in the
document text, and why it is deliberate.

## 3. Dataset: BFCL v3

`export_dataset.py` prepares the standard
[Berkeley Function Calling Leaderboard v3](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard)
categories without introducing a new data convention:

- Source: BFCL v3 (`simple` / `live_simple` / `live_multiple` / `live_irrelevance`)
- Tool names: `sanitize_name()` (`[^a-zA-Z0-9_-] → _`, prefix `tool_` if it
  starts with a digit, truncate to 64)
- Corpus: `function_pool()` de-duplicated by function name across categories
- Questions: 1,710 across three categories (1 more is dropped for a dataset
  defect, see [Limitations](#limitations))
- Parameter rendering: the raw BFCL JSON schema (`type: dict` + `properties` +
  `required`)

| Item | Count |
|---|---|
| Tool corpus | **1,094** |
| Queries | **1,710** (simple 400 / live_simple 258 / live_multiple 1052) |
| Gold answers per question | 1 (no multi-answer questions) |

### Attribution

The tool corpus and queries are derived from the
[Berkeley Function Calling Leaderboard (BFCL) v3](https://gorilla.cs.berkeley.edu/leaderboard.html)
dataset, distributed by the Gorilla team on
[Hugging Face](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard)
under the Apache License 2.0. `benchmarks/corpus.json` and
`benchmarks/queries.json` are the exported, de-duplicated, name-sanitized forms
used here; they are regenerated from the upstream dataset by
`benchmarks/export_dataset.py`. See the upstream repository for the original
data and its citation.

## 4. Method: isolating "only the ranker differs"

1. **The baseline is imported, never re-typed.** §5 imports the `Bm25Ranker`
   *and* `createToolSearchDocument` of whatever Pi resolves on this machine
   (1.5.0 here); the harness throws rather than fall back to a copy of an older
   ranker. A baseline that is a transcription of last year's release measures
   nothing a user can install, so there is no pinned version and no fallback:
   the number moves when Pi moves.
2. **The document text differs in exactly one way, and the harness proves it.**
   Every zvec configuration in §5 ranks this repo's `buildDocument`, which is
   `name name_words description schemaText namespace…` — the same text Pi emits,
   with the tool name prefixed. The prefix is not an accident: Pi's ranker
   scores a separate name field at 3× and sorts exact-name matches first, so
   stripping the name would hand zvec strictly less signal than Pi keeps
   externally. `meta.document_diff` classifies all 1,094 documents:
   **0 identical, 1,094 differ only by that name prefix, 0 substantive
   differences.** The comparison is therefore "same description and schema, plus
   a name the other side weights separately", not "different documents".
3. **Same k.** Both take 8 (Pi's `DEFAULT_TOOL_SEARCH_LIMIT`). The extension
   over-fetches 64 candidates per channel (it used to take 16) and then filters
   already-active tools; with an empty active set that is a larger candidate pool
   than the baseline's 8 — an advantage for the extension, measured in §5 and
   disclosed in [Limitations](#limitations).
4. **A fresh index instance per configuration.** `ZvecToolIndex` caches query
   embeddings internally; reusing one across configurations would "gift" latency
   to later ones, so each configuration re-runs `openOrBuild` (hitting the disk
   cache, sub-second).
5. **Metrics**: Recall@k (k=1/4/8, hit = 1), MRR@8, p50/p95 latency; confidence
   intervals from 2,000 percentile bootstraps; **cross-system comparison uses a
   paired bootstrap** (same questions, resampled differences), far more sensitive
   than comparing two marginal intervals.
6. **Token and end-to-end** numbers come from real Pi sessions
   (`pi --mode json`), reading the model's self-reported token counts from the
   transcript's `usage` field — not estimated, not converted from characters.

## 5. Retrieval quality (1,094 tools / 1,710 questions)

| Config | Document text | Ranker | R@1 | R@4 | R@8 | MRR@8 | p50 | p95 |
|---|---|---|---|---|---|---|---|---|
| `bm25_pi` | Pi 1.5.0 official | Pi BM25, imported (baseline) | 52.4 | 74.5 | 81.5 | 0.6256 | 26.6 | 62.0 |
| `bm25_cjk` | `buildDocument` | This extension's BM25 fallback | 53.6 | 73.7 | 81.4 | 0.6345 | 9.5 | 15.4 |
| `zvec_dense` | `buildDocument` | dense only | 50.1 | 75.3 | 84.9 | 0.6204 | 9.2 | 20.8 |
| `zvec_fts` | `buildDocument` | zvec FTS only (native BM25, `standard`) | 51.9 | 76.4 | 84.0 | 0.6323 | 1.6 | 4.4 |
| `zvec_sparse` | `buildDocument` | hand-rolled TF-IDF only (replaced) | 50.6 | 74.1 | 81.5 | 0.6169 | 0.4 | 1.0 |
| `zvec_hybrid` | `buildDocument` | dense 0.5 + zvec BM25 0.5, pool 16 (old default) | 59.1 | 82.8 | 89.5 | 0.7002 | 9.3 | 18.3 |
| `zvec_hybrid_p64` | `buildDocument` | dense 0.5 + zvec BM25 0.5, pool 64 (previous default) | 60.8 | 84.0 | 91.0 | 0.7150 | 15.0 | 51.9 |
| **`zvec_hybrid_two_views`** | `buildDocument` + `buildNameDocument` | **dense_full 0.20 + dense_names 0.40 + zvec BM25 0.40, pool 64 (v3 default, §5.2)** | **62.8** | **85.7** | **91.5** | **0.7315** | 15.2 | 43.9 |
| `zvec_rrf` | `buildDocument` | reciprocal rank fusion, k=60 | 58.0 | 82.2 | 90.3 | 0.6934 | 8.4 | 17.4 |
| `zvec_hybrid_benchtext` | richer `render_tool_text` | dense 0.5 + zvec BM25 0.5 | 58.2 | 81.9 | 89.9 | 0.6942 | 9.2 | 19.6 |

The tokenizer is not held constant in this table: the `standard` rows are the
shipped tokenizer, and the FTS variants are broken out in
[Tokenizer](#tokenizer-the-default-is-not-the-ceiling) below.

The recall/MRR columns are deterministic (same store, same queries, repeated
runs); the latency columns are one warm run on a loaded machine and are **not**
comparable across sections. `zvec_hybrid_p64` has measured 9.0, 10.3 and 15.0 ms
p50 in three runs of this same harness — the 15.0 ms row above is one machine
state, not a configuration property. The two-view row came from a `run_retrieval`
run that measured both layouts back to back: 13.8 → 15.2 ms p50 and 35.5 → 43.9 ms
p95 in that run, while §6's dedicated sweep finds no difference at all — see the
note there. Read the p50 column for order of magnitude and for ratios inside one
run, nothing else.

`bm25_pi` is the installed package, not a copy of it: same ranker object, same
document text. Its 26.6 ms p50 is Pi re-tokenizing all 1,094 documents on every
call (§6 measures the same thing end to end at 20.8 ms; the gap between the two
is this machine, not a code path). No row here is a re-implementation, so every
delta is what you get by installing the extension over the Pi you already have.

Paired comparison (vs `bm25_pi`, in pp):

| Config | ΔR@1 | ΔR@4 | ΔR@8 | ΔMRR | R@8 W/L/T |
|---|---|---|---|---|---|
| `zvec_hybrid` | **+6.67 [+4.39,+8.95]** | **+8.30 [+6.55,+10.06]** | **+7.95 [+6.32,+9.53]** | +0.0746 | 172 / 36 / 1502 |
| `zvec_hybrid_p64` | **+8.36 [+6.14,+10.70]** | **+9.47 [+7.66,+11.17]** | **+9.47 [+7.84,+11.05]** | +0.0895 | 190 / 28 / 1492 |
| `zvec_rrf` | **+5.56 [+3.10,+8.01]** | **+7.72 [+5.91,+9.53]** | **+8.77 [+7.19,+10.41]** | +0.0678 | 181 / 31 / 1498 |
| `zvec_hybrid_benchtext` | **+5.85 [+3.45,+8.13]** | **+7.43 [+5.56,+9.18]** | **+8.36 [+6.67,+10.12]** | +0.0687 | 189 / 46 / 1475 |
| `zvec_fts` | −0.47 [−2.46,+1.52] | **+1.87 [+0.29,+3.51]** | **+2.51 [+1.11,+3.98]** | +0.0067 | 101 / 58 / 1551 |
| `zvec_dense` | −2.28 [−5.09,+0.47] | +0.82 [−1.29,+2.98] | **+3.33 [+1.29,+5.38]** | −0.0051 | 183 / 126 / 1401 |
| `zvec_sparse` | −1.81 [−3.98,+0.47] | −0.41 [−2.40,+1.64] | −0.06 [−1.70,+1.64] | −0.0087 | 114 / 115 / 1481 |
| `bm25_cjk` | +1.17 [−0.88,+3.10] | −0.76 [−2.46,+0.99] | −0.12 [−1.58,+1.35] | +0.0090 | 82 / 84 / 1544 |

By BFCL scenario (R@4 / R@8):

| Scenario (questions) | `bm25_pi` | `zvec_hybrid` p16 | `zvec_hybrid_p64` (shipped) | Delta (shipped) |
|---|---|---|---|---|
| simple (400) | 90.2 / 93.2 | 94.0 / 97.0 | 94.2 / 97.0 | +4.0 / +3.8 |
| live_simple (258) | 58.9 / 65.5 | 61.6 / 72.5 | 64.3 / 75.2 | +5.4 / +9.7 |
| live_multiple (1052) | 72.3 / 81.0 | 83.7 / 90.8 | 84.9 / 92.6 | **+12.5 / +11.6** |

The gap is largest on `live_multiple` (one question, several plausible
functions, the surface forms do not overlap) and smallest on `simple` (where tool
names appear in the question literally). `live_simple` is the thinnest margin at
pool 16 (+2.7pp R@4, +7.0pp R@8); the wider pool takes it to +5.4 / +9.7. Those
are paraphrased single-tool questions — the ones a real user writes — which is
the clearest single argument for the pool change.

### What changed since the TF-IDF run

The lexical channel used to be a hand-rolled TF-IDF sparse vector owned by this
extension; it is now zvec's own FTS index (`ZVecIndexType.FTS`, `standard`
tokenizer with `lowercase` + `stemmer`), so the vocabulary, the IDF table and the
BM25 statistics live inside the segment. The dense channel, the document text and
the 0.5/0.5 fusion are unchanged, which makes the two runs directly comparable:

| | TF-IDF lexical | zvec FTS lexical |
|---|---|---|
| `zvec_hybrid` R@1 / R@4 / R@8 | 55.8 / 81.8 / 89.6 | **59.1 / 82.8 / 89.5** |
| `zvec_hybrid` MRR@8 | 0.6792 | **0.7002** |
| lexical alone R@1 (hand-rolled TF-IDF vs zvec FTS) | 49.9 | **51.9** |

The gain is concentrated at the top: +3.3pp R@1 and +0.021 MRR, with R@8 flat
(89.6 → 89.5). The TF-IDF column is the earlier run; 48 queries were re-exported
since (§Real bugs), so read the FTS column as current and that column as
historical. The most likely cause is the stemmer (`emails` → `email`, `searching`
→ `search`), which the hand-rolled analyzer lacked; the effect is the one the
earlier run's Limitations section predicted. The lexical half improved on its
own as well — `zvec_fts` 51.9 R@1 against the replaced analyzer's 49.9 — so this
is not only a better fusing result. `zvec_sparse` is kept as the ablation of the
analyzer that was replaced; it is computed outside the index, which is why the
harness can still run both.

Latency moves the other way: the FTS query is a real index lookup per call, so
hybrid p50 rose from ~6.9 ms (TF-IDF run) to ~10 ms and p95 from ~14.7 ms to
~25 ms. Both remain an order of magnitude below a model call.

### RRF instead of the weighted sum

`zvec_rrf` feeds the *same* candidate lists through reciprocal rank fusion
(`score = Σ 1/(k + rank)`, k=60 — the Cormack constant) instead of the min-max
weighted sum, so the only difference from `zvec_hybrid` is the fusion rule.

| | ΔR@1 | ΔR@4 | ΔR@8 | ΔMRR@8 | R@1 W/L/T |
|---|---|---|---|---|---|
| `zvec_rrf` − `zvec_hybrid` | −1.11 [−2.34,+0.18] | −0.58 | +0.82 [−0.06,+1.70] | −0.0068 | 53 / 72 / 1585 |

RRF buys R@8 (+0.8pp, 90.3% — the best R@8 among the pool-16 rows) at the cost of
the head: R@1 −1.1pp and MRR@8 −0.007. That is the expected shape. RRF reads
only the order each channel produced and gives rank 1 and rank 2 almost the same
credit, so it reshuffles the top of the list; the weighted sum can also use *how
far ahead* the first hit was, which on this corpus is real signal (BM25 scores
are not rank-linear).

Sweeping RRF's damping constant on the same dev/held-out split shows the loss is
not a badly chosen `k`:

| k | dev R@1 / R@4 / R@8 / MRR | held-out R@1 / R@4 / R@8 / MRR |
|---|---|---|
| 10 | 57.2 / 83.0 / 90.3 / 0.6907 | 58.7 / 81.7 / 90.3 / 0.6968 |
| 30 | 57.2 / 82.5 / 90.4 / 0.6902 | 58.7 / 82.0 / 90.3 / 0.6969 |
| **60 (standard)** | 57.2 / 82.5 / 90.4 / 0.6901 | 58.7 / 81.9 / 90.2 / 0.6968 |
| 100 | 57.2 / 82.4 / 90.4 / 0.6898 | 58.7 / 81.8 / 90.2 / 0.6966 |

Flat from 10 to 100, and every point sits below the weighted sum's held-out MRR
of 0.6989 (0.5/0.5). **Conclusion: keep 0.5/0.5 as the default and ship RRF as a selectable
mode** (`searchWith(query, k, { fusion: "rrf" })`) for the corpus where rank-8
coverage matters more than the head: it is the strongest configuration here on
`live_simple` R@8 (74.4% vs 72.5% weighted, 65.5% baseline), at the price of
−1.1pp R@1 overall.

### Tokenizer: the default is not the ceiling

zvec exposes four tokenizers (`standard`, `ngram`, `jieba`, `whitespace`), three
filters (`lowercase`, `ascii_folding`, `stemmer`) and one `extraParams` JSON
object: `max_token_length` (standard), `ngram_min`/`ngram_max`/`token_chars`
(ngram), `jieba_dict_dir`/`user_dict_path`/`cut_mode` (jieba), `stemmer_lang`
(stemmer). The shipped index uses `standard` + `lowercase` + `stemmer` and sets
no `extraParams`.

The alternatives were measured, not guessed. `standard`'s only knob
(`max_token_length`) and `ascii_folding` leave every number unchanged on this
corpus; `token_chars` belongs to the ngram tokenizer (it cannot make `standard`
split `snake_case`); `whitespace` is strictly worse, because it keeps punctuation
inside tokens. Each variant needs its own store — the tokenizer is baked in at
build time — which is why the harness keys the index directory by tokenizer.

| Config | Tokenizer | R@1 | R@4 | R@8 | MRR@8 | p50 | p95 | Store |
|---|---|---|---|---|---|---|---|---|
| `zvec_fts` | standard (shipped) | 51.9 | 76.4 | 84.0 | 0.6323 | 1.6 | 4.4 | 7.5 MB |
| `zvec_fts_ngram` | ngram 3–3 | **56.8** | 74.6 | 80.9 | 0.6537 | 14.0 | 37.9 | 15 MB |
| `zvec_fts_jieba` | jieba | 51.5 | 75.2 | 83.0 | 0.6276 | 2.1 | 6.1 | 7.5 MB |
| `zvec_hybrid` | standard, pool 16 | 59.1 | 82.8 | 89.5 | 0.7002 | 9.3 | 18.3 | 7.5 MB |
| **`zvec_hybrid_p64`** | **standard, pool 64 (shipped)** | 60.8 | 84.0 | 91.0 | 0.7150 | 15.0 | 51.9 | 7.5 MB |
| `zvec_hybrid_ngram` | ngram 3–3 | 61.6 | 81.8 | 87.6 | 0.7119 | 22.4 | 51.0 | 15 MB |
| `zvec_hybrid_ngram23` | ngram 2–3 | 61.0 | 80.8 | 86.9 | 0.7024 | 55.6 | 127.1 | 20 MB |
| **`zvec_hybrid_ngram44`** | **ngram 4–4** | **61.5** | **83.4** | 89.4 | 0.7166 | 14.2 | 35.0 | 17 MB |
| `zvec_hybrid_ngram44_p64` | ngram 4–4, pool 64 | **62.7** | **84.2** | **91.1** | **0.7280** | 17.4 | 41.5 | 17 MB |
| `zvec_hybrid_ngram_nostem` | ngram 3–3, no stemmer | 61.7 | 81.9 | 87.7 | 0.7120 | 22.4 | 52.6 | 15 MB |
| `zvec_hybrid_jieba` | jieba | 60.1 | 82.7 | 89.5 | 0.7059 | 9.4 | 20.2 | 7.5 MB |

Paired against the shipped configuration (W/L/T is R@1):

| Comparison | ΔR@1 | ΔR@4 | ΔR@8 | ΔMRR@8 |
|---|---|---|---|---|
| ngram 4–4 − shipped | **+2.4** | +0.6 | −0.1 | +0.0164 |
| ngram 4–4 @ 64 − shipped @ 64 | **+1.9** | +0.2 | +0.1 | +0.0130 |
| ngram 3–3 − shipped | **+2.5** | −1.0 | **−1.9** | +0.0117 |
| jieba − shipped | +1.0 | −0.1 | 0.0 | +0.0057 |
| ngram 3–3 FTS only − shipped FTS only | **+4.9** | −1.8 | **−3.1** | +0.0214 |

The harness emits a paired bootstrap only against `bm25_pi`, so these rows are
point estimates from the table above rather than CI-bracketed deltas; the
`zvec_hybrid_ngram44`/`zvec_hybrid_ngram44_p64` rows against the baseline are
bracketed (+9.06 [+6.84,+11.46] and +10.35 [+8.13,+12.63] R@1).

**ngram(4–4) is the only variant that improves the head without paying at the
tail**: +2.4pp R@1 and +0.016 MRR at pool 16, with R@4 +0.6 and R@8 −0.1. It
reaches 61.5% R@1 — 9.06pp over `bm25_pi` — where the standard pool-16
configuration is at +6.67pp.

At the **shipped pool the same swap is smaller**: +1.9pp R@1, +0.013 MRR,
+0.2 R@4, +0.1 R@8 (62.7 / 84.2 / 91.1). That is the informative part — part of
what a 4-gram index buys (extra lexical hooks into `snake_case` identifiers) is
what the wider candidate pool also buys, so the two knobs overlap instead of
adding up. ngram(3–3) buys about the same R@1 and gives back 1.9pp R@8;
ngram(2–3) is both slower (60 ms p50) and worse. On the ngram tokenizer the
stemmer is inert (61.7 without it vs 61.6 with, MRR 0.7120 vs 0.7119), as
expected for 3-character slices. jieba is statistically indistinguishable from
`standard` on English, which is why it was not adopted: an extra dictionary for a
+1.0pp point estimate.

What ngram breaks is non-Latin queries shorter than the gram size. On the
bilingual fixture corpus:

| Query | standard | ngram 3–3 | ngram 4–4 | jieba |
|---|---|---|---|---|
| `钉钉` (2 chars) | ✓ | ✗ | ✗ | ✓ |
| `股价` (2 chars) | ✓ | ✗ | ✗ | ✓ |
| `给钉钉群发送一条消息` (10 chars) | ✓ | ✓ | ✓ | ✓ |
| `mail` (infix of `send_email`) | ✗ | ✓ | ✓ | ✗ |

A 2-character Chinese query produces no 4-gram at all, so the FTS channel
returns nothing and `search` degrades to dense-only for that query — a real
regression for CJK users. Add the cost and the trade is clear: p50 9.3 → 14.2 ms
at pool 16 and 15.0 → 17.4 ms at pool 64, store 7.5 → 17 MB (2.3×), for +1.9pp
R@1 at the shipped pool — inside this harness's run-to-run spread.

**Decision: keep `standard` as the default, expose the tokenizer as an option.**
`openOrBuild(..., { fts: { tokenizer: "ngram", extra: { ngram_min: 4, ngram_max: 4 } } })`
gives the head gain to an English-only tool set, and the corpus signature
includes the tokenizer so the two stores can never be confused. The structural
follow-up — two FTS fields (standard for CJK, ngram for `snake_case`) fused with
dense in three channels — was measured rather than argued: the third channel
adds nothing on top of a wide pool (see
[Where the remaining 9pp is](#where-the-remaining-9pp-is-not-the-fusion)), so
it is not implemented.

### The candidate pool was the ceiling

The fusion can only reorder what the two channels hand it. The extension used
to over-fetch `limit * 2` = 16 candidates, which made 16 the hard ceiling on
what a 0.5/0.5 sum could ever promote. Widening it (`pool`, per channel, same
documents, same tokenizer, same arithmetic):

| pool | R@1 | R@4 | R@8 | MRR@8 | p50 | ΔR@8 vs `bm25_pi` |
|---|---|---|---|---|---|---|
| 16 (old default) | 59.1 | 82.8 | 89.5 | 0.7002 | 9.3 | +7.95 [+6.32,+9.53] |
| 32 | 60.2 | 83.9 | 90.5 | 0.7103 | 9.7 | +9.01 [+7.37,+10.58] |
| **64 (shipped)** | **60.8** | **84.0** | **91.0** | **0.7150** | 15.0 | **+9.47 [+7.84,+11.05]** |
| 128 | 60.8 | 84.4 | 91.2 | 0.7159 | 13.8 | +9.65 [+7.95,+11.29] |
| 256 | 61.1 | 84.2 | 90.9 | 0.7167 | 13.7 | +9.36 [+7.66,+11.05] |

The shape matters more than the size: **+1.5pp R@8, +1.2pp R@4 and +1.7pp R@1**,
and flat past 64. The p50 column is deliberately not sellable: it is not
monotone (9.3–15.0 ms) because the pool's cost is smaller than this machine's
run-to-run noise. In the quietest back-to-back pair the same two configs were
9.0 and 9.9 ms; in this run 9.3 and 15.0 ms — i.e. the pool costs somewhere
between ~1 and ~6 ms p50 at this scale, and nothing here should be read as a
latency claim.
Two control rows say where the gain comes
from rather than from "more candidates are always better":

| Single channel, pool 16 → 256 | R@1 | R@4 | R@8 |
|---|---|---|---|
| `zvec_dense` → `zvec_dense_p256` | 50.1 → 50.1 | 75.3 → 75.3 | 84.9 → 84.9 |
| `zvec_fts` → `zvec_fts_p256` | 51.9 → 51.9 | 76.4 → 76.4 | 84.0 → 84.0 |

Identical to the last digit. A single channel's own top-8 does not change when
its list grows, so the win is not "better candidates"; it is the *rank gap
between the two lists* that a wide pool is allowed to close — a tool ranked
20th by dense and 30th by FTS merges near the top, and at pool 16 it could not
enter at all. `zvec_rrf` shows the same thing smaller (90.3 → 89.5 → 89.9): RRF
only reads rank, so a wider pool helps it much less.

**Decision: `CANDIDATE_POOL = 64` in `src/index.ts`** — the last pool size where
the curve is still rising; 128 buys +0.2pp R@8 for 4× the candidates.

### Where the remaining 9pp is (not the fusion)

At pool 128 the right tool is inside the union of the two candidate lists
**98.9%** of the time (dense 97.7%, FTS 95.5% — `benchmarks/run_rerank.ts`), yet
the fused order only puts it in the top 8 **91.2%** of the time. So ~7.7pp is
lost in *ordering*, and that is the only place left to win. Everything below
was implemented and measured against the pool-128 baseline; none of it moved
R@8 (`benchmarks/run_channels.ts`, `run_rerank.ts`, `run_docview.ts`):

| Attempt | What changed | R@8 | Δ vs two-channel |
|---|---|---|---|
| three channels | + FTS ngram(4,4) as its own store, 5 weightings | 90.2–91.4 | −1.0 … +0.2 |
| four channels | + FTS over a name-only store, 3 weightings | 90.9–91.3 | −0.3 … +0.1 |
| z-score fusion | no min-max stretching | 90.6 | −0.6 |
| top-M normalization | scale from each channel's top 8/16/32 | 88.4–90.5 | −2.8 … −0.7 |
| FTS hit bonus | +0.10 / +0.20 for FTS top-8 members | 90.9 / 89.5 | −0.3 / −1.7 |
| lexical coverage rerank | +coverage of query terms, 0.05–0.8 | 90.9–91.3 | flat |
| FTS without the parameters | same analyzer, `name+description` only | 89.6–89.7 | **−1.3 … −1.4** (§5.1) |
| second dense view | embed `name + description` only, fuse 3–4 views | 91.0–91.6 | −0.2 … +0.4, R@1 **+2.0** (§5.1) |
| parameter names only, both channels | drop every per-property `description` | 89.5 | −1.5 (§5.2) |
| parameters truncated to 40 tokens | keep the block, shrink it, both channels | 90.9 | −0.1 … −0.3 (§5.2) |

The multi-channel rows are the interesting negative: `standard` and ngram
lexical lists are less redundant than expected, and adding a name-only store
did not help either — the fused order was already close to what those channels
can say. Five ngram weightings and three name weightings bracket the outcome:
the best point estimate (+0.23pp) is inside a ±0.5pp CI, and it costs two extra
stores and +1.3 ms p50.

The one row that *does* move is the second dense view. The shipped document is
`name name_words description params namespace`, so a tool with twenty parameters
has its description diluted by the parameter block — and §5.2 shows that the part
doing the diluting is the per-property `description` prose, not the property
names. Two ways of shortening it were measured: `name + description` only (R@1
60.8 → 62.6, R@8 flat) and property names only, no per-property descriptions
(+2.05pp R@1 / +1.70pp R@4 at the 0.20/0.40/0.40 weighting). The property-name
variant is the one that **shipped in v3**, because it is the only second-view
layout here whose R@8 does not go negative: 62.8 / 85.7 / **91.5** — the gain is
at the head *and* nothing is lost behind it.

The failures themselves explain the saturation. Of the 154 missed questions at
pool 128, most retrieve a *sibling* of the expected tool — the corpus keeps
several tools per capability (`calculate_probability` vs
`card_game_probability.calculate` vs `deck_of_cards.odds`;
`get_current_weather` vs `current_weather_condition` vs `weather_in_location`;
`get_event_date` vs `european_history.get_event_date`), and 61 leaf names in
the corpus are shared by 164 tools. A ranker cannot separate those, and an
agent handed the sibling is not worse off. That is the honest reading of
R@8 ≈ 90%: the remaining gap is largely label ambiguity in the corpus, not a
missing signal in the index.

### What the 154 misses actually are

`benchmarks/run_badcases.ts` replays the shipped configuration and keeps every
failure with its fused list, each channel's own rank for the gold, the score gap
to the 8th result, and the score span each channel was normalized over
(`benchmarks/results/badcases.json`). Sorted by where the gold was:

| Bucket | Definition | Queries |
|---|---|---|
| not in the candidate pool | gold in neither channel's 64 | 25 |
| fusion demoted it | gold in one channel's top 8, fused rank 9 or worse | 41 |
| both channels ranked it low | gold inside a channel's 64, 9th or worse in both | 88 |

An oracle over the same two 64-lists scores **98.5%**, so of the 9.0pp missing to
100%, 1.5pp is candidate generation and 7.5pp is ordering.

**82% of it is not ours.** Every query is also put through the installed Pi in
the same run (`vs_baseline`): 1,366 both get, 190 only this extension gets,
**126 both miss**, and **28 only the baseline gets** — 1.6pp of the benchmark.
Those 28 are the whole honest cost of the swap, and they cluster exactly where
Pi's `Bm25Ranker` has a signal this index does not: 11 of the 28 are weather
tools, 6 more are sibling families (cards/probability, restaurant), and Pi puts
the gold 5th–7th because the query contains the tool's *name*, which Pi scores
as a separate 3×-weighted field with an exact-name bonus (§2).

**What the 154 have in common.** Assigned by the first rule that fires, so the
four rows are a partition of the misses (`causes` in `badcases.json`):

| Cause | Rule | Misses | pp |
|---|---|---|---|
| one capability family | gold is one of the 23 weather tools | 45 | 2.63 |
| a transport, not a task | gold *runs* something — a shell command, an HTTP GET, a hand-off to a human | 28 | 1.64 |
| same capability, other name | the tool that took the slot shares a name token with the gold, or its document is within 0.6 cosine | 31 | 1.81 |
| a different tool | none of the above | 50 | 2.92 |

The transport row is worth naming: `cmd_controller_execute` alone takes 13 of its
28 ("list c drive", "open calculator app using the command called start calc",
"kill vs code using taskkill"). Its description is "Executes a specified command
in the Windows operating system" — the query says nothing about the tool and
everything about the payload. `requests_get`, `search_web_tool`,
`HNA_WQA_search`, `record` and `answer_question` are the same shape. A retriever
matches task text against task text; for these there is no task text to match.

The 50 "different tool" rows are the residual a better model would have to earn,
and they are not one thing: arithmetic phrased as a sentence ("what do I get if I
add 5.0 to 3.0" → `sum`, absent from both lists), CJK queries against English
descriptions (a Chinese KFC order → `uber_eat_order`), and queries that name an
entity the description never mentions ("who is ji sung park" → `HNA_WQA_search`).
45 of the 50 are missed by the installed Pi as well.

**Most of it is one capacity cluster.** 98 queries target one of the 23 tools that
mention "weather" in their name or description. On those: R@1 **8.2%**, R@4
23.5%, R@8 **54.1%** — against 3.1 / 14.3 / 32.7 for the installed Pi. Drop the
cluster and R@8 is **93.2%** (n = 1,612). The sharpest case is `get_current_weather`
(23 queries, R@8 **4.3%**): for "Retrieves the current temperature and humidity for
a specific location", the ranker returns `current_weather_condition` — "Get the
current weather conditions of a specific city including temperature and humidity"
— 14 times. The query says "Riga, Latvia, current temperature"; nothing in it
identifies the provider, and the corpus carries `Weather_1_GetWeather`,
`api_weather`, `weather_get`, `OpenWeatherMap_get_current_weather`,
`open_meteo_api_fetch_weather_data` and a dozen more for the same job. No ranker
can separate those, and a wider pool cannot either: the label is the only signal.

**Top-level descriptions predict it without the retriever.** Bucketing all 1,710
queries by how many *other* tools have a description with Jaccard ≥ 0.4 against
the gold's:

| Near-identical siblings | Queries | R@4 | R@8 |
|---|---|---|---|
| none | 1,296 | 87.7% | **93.5%** |
| one | 204 | 86.8% | 92.2% |
| two or more | 210 | 58.6% | **74.3%** |

12% of the benchmark sits in the last row and supplies 54 of the 154 misses. This
is the same effect as the weather cluster, measured corpus-wide instead of by hand.

**The 41 "demoted" cases are a fusion trade, not a bug.** In every one of them the
gold was in exactly one channel's top 8 — 22 lexical-only, 19 dense-only — never in
both. The tool that took its slot was in both channels' top 8 in 28 of the 41. Under
0.5/0.5 min-max fusion a candidate in both lists collects two normalized scores and
a candidate in one list can only ever collect half the total, so a lone hit has to be
near the top of its own channel to survive; median fused rank 11, and 19 of the 41
were within 0.05 of the cut. The two channels also arrive on completely different
scales — median score span 0.29 for dense cosine, 12.4 for BM25 — and min-max
stretches both to [0, 1], so the fusion cannot tell "this channel is confident" from
"this channel is guessing". That is exactly the failure mode RRF was measured for,
and RRF is worse overall (89.5 vs 91.0 at the shipped pool; it only wins at pool 16,
90.3 vs 89.5), so this is a trade to understand, not a line to fix.

**The 25 pool misses are paraphrase with no lexical hook at all.** "I need the
numbers [1, 54, 3, 1, 76, 2343, 21] arranged from the smallest to the largest" →
gold `sort_array` ("Sorts an array of integers in ascending order"); "Could you tell
me what I get if I add 5.0 to 3.0?" → `sum`; "I need to remember to 'go to Goa'" →
`todo`. No content word is shared, and the 384-d multilingual MiniLM places them
past rank 64 in both channels. That is the 1.5pp only a better embedding model (or
query expansion) reaches — not a bigger pool.

### 5.1 What does move the head, and what cannot

The oracle split above says where to look: 1.5pp of the missing 9.0 is candidate
*generation* and 7.5pp is *ordering*, and at R@1 that ordering gap is the whole
story — 516 of the 1,710 queries (30%) already have the gold at rank 2–8: they
were retrieved and then ordered wrong. So the question is "can anything reorder
the head", and `benchmarks/run_head.ts` answers it at the **shipped pool of 64**
(its control row reproduces 60.8 / 84.0 / 91.0 / 0.7150 exactly, so the harness
is measuring the shipped ranker, not a cousin of it):

| Configuration | Stores | R@1 | R@4 | R@8 | MRR@8 | ΔR@1 | ΔR@4 |
|---|---|---|---|---|---|---|---|
| shipped | 1 | 60.8 | 84.0 | 91.0 | 0.7150 | — | — |
| FTS on `name+description`, no parameters | 2 | 58.1 | 82.9 | 89.7 | 0.6954 | **−2.69 [−4.56,−0.70]** | −1.11 [−2.51,0.24] |
| ↑ dense 0.55 / FTS 0.45 | 2 | 58.5 | 82.6 | 89.6 | 0.6976 | −2.28 [−4.15,−0.41] | −1.40 [−2.75,−0.18] |
| FTS_full 0.3 + FTS_short 0.3, keep both | 2 | 60.6 | 84.6 | 91.2 | 0.7151 | −0.18 [−1.81,1.35] | +0.58 [−0.41,1.58] |
| description twice in the document | 1 | 61.5 | 84.7 | 91.1 | 0.7191 | +0.70 [−0.23,+1.64] | +0.76 [−0.12,+1.64] |
| ↑ + idf name boost 0.1 | 1 | 61.9 | 84.7 | 91.1 | 0.7213 | +1.11 [+0.12,+2.11] | +0.76 |
| dense on `name+description` + FTS on the shipped text | 2 | 62.2 | 84.6 | 91.1 | 0.7238 | +1.40 [−0.06,+2.92] | +0.64 |
| two dense views + FTS, 0.30/0.30/0.40 | 2 | **62.5** | 84.9 | 91.3 | 0.7271 | **+1.75 [+0.58,+2.87]** | **+0.94 [+0.06,+1.93]** |
| + FTS on the short store too (four views) | 2 | 62.6 | **85.6** | 91.1 | 0.7266 | +1.81 [+0.23,+3.39] | **+1.64 [+0.47,+2.81]** |
| description-twice + short view + FTS | 2 | 62.2 | 85.0 | 91.1 | 0.7257 | +1.46 [+0.29,+2.63] | +0.99 [0.00,+2.05] |
| ↑ + idf name boost 0.4 | 2 | 62.6 | 85.1 | 91.2 | 0.7278 | +1.87 [+0.64,+3.10] | +1.17 [+0.18,+2.22] |

Four things are established by this table, and §5.2 splits the first one further.

**The two channels want opposite things from the same text, and this is the
useful part.** Dropping the parameters from the *dense* side helps (+1.75pp
R@1); dropping them from the *lexical* side costs **−2.69pp R@1 [−4.56,−0.70]
and −1.29pp R@8 [−2.34,−0.29]**, and the FTS channel measured alone falls from
51.9 / 76.4 / 84.0 to 47.4 / 69.0 / 78.2 (`fts_full_only` vs `fts_short_only`).
The reason is mechanical: mean-pooling a document into one 384-d vector spends
the same budget on `city`, `location`, `date`, `subject` as on the description
and the average washes the prose out, whereas BM25 scores term by term and
those parameter names are *exact anchors* — the query says "weather in Riga"
and the tool's `location` property is the only thing that says location. Length
normalization does penalize a twenty-parameter document, but the match is worth
more than the penalty: over the 1,710 queries the gold is in the full-document
FTS list 1,610 times and in the short one 1,562, and the split is asymmetric —
**62 queries lose the gold when the parameters go, only 14 gain it** (1,548 in
both, 86 in neither). Keeping both lexical lists recovers all of that and adds
nothing (60.6 / 84.6 / 91.2, ΔR@1 −0.18 [−1.81,1.35]) for one more query path,
so the parameters stay in the FTS document.

**The dense channel was reading half of each document.** Repeating the description
inside the one shipped document — `name name_words description params namespace
description` — is worth +0.7pp R@1 and +0.8pp R@4 on its own, with no second
store, no extra embedding and no extra query cost; it is the cheapest change in
the whole report. A second vector field over `name + description` (dropping the
parameter names instead of down-weighting them) is worth +1.75pp R@1 and
+0.94pp R@4 with a significant CI at both k, which says the dense channel was
only ever reading the first half of each document. §5.2 then shows that the
useful half of the parameters is the *names*: dropping only the per-property
descriptions beats dropping the whole block (+1.52/+1.93 vs +1.40/+0.64).

**The two fixes are the same fix.** Description-twice and a second short view
both land at 62.2–62.6 R@1 and 85.0–85.6 R@4; combining them adds nothing
(62.6). There is one missing signal here — how much of a document is prose
versus field names — and two ways to buy it. The second view costs 1.84× the
store (7.5 MB → 13.8 MB) and one more query embedding; description-twice costs a
re-index and nothing else. But description-twice also breaks the property the
whole report rests on: the ranked document has to stay byte-identical to Pi's
`createToolSearchDocument` (§4), otherwise "only the ranker differs" stops being
true and the 1,094/1,094 `differs_only_by_name_prefix` result in §4 becomes
false. It is a price tag on the missing signal, not a candidate change — the
parity-preserving way to buy the same signal is the extra view.

**A name match is not that signal.** Pi's structural advantage over the 28
document-only misses is a 3×-weighted name field with an exact-name bonus
(above), so the obvious move was to reproduce it: after fusion, add
`λ · (idf-weighted share of the query's content tokens that appear in the tool
name)`, λ ∈ {0.05, 0.1, 0.2, 0.4}. On the shipped configuration it does
**nothing** (60.5–60.8 R@1 at every λ, all CIs straddling zero), and on top of a
better view it is worth +0.2…+0.4pp — inside the CI of the view change it is
attached to. A name-only dense *store* is worse than nothing (59.2 R@1,
−1.58 [−3.10,−0.06]). Names are already in the document text; making them a
separate channel only re-asserts what the two channels agree on.

**Ordering the head with one channel destroys it.** The cheapest possible
second stage — keep the fused set, permute the top 8 (or 16) by one view's own
score — is catastrophic for every view: R@1 51.1 (dense short), 50.3 (dense
full), 52.2 (FTS), 56.7 (max of the two dense views) against 62.5 for the fusion
that produced the window, i.e. **−4 to −10pp**. The fusion is already the best
available ordering of what it retrieved; the head can only be moved by a *new
signal*, never by re-reading an old one.

What is left beyond the document view is not a knob. The 25 pool misses and the
CJK/arithmetic queries need a different embedding model or a cross-encoder
reranker over the top 8–32, and neither is in this build: a MiniLM-class
cross-encoder costs tens of milliseconds per query on CPU — more than the entire
current p50 of 15 ms — and any new embedder means a new model download, a full
re-index and a full re-benchmark. Those are the two changes worth prototyping
next, in that order of cost, and neither is claimed here.

### 5.2 Which half of the parameters carries the signal

§5.1 showed that the parameter block dilutes the dense channel and anchors the
lexical one. "Parameters" is not one thing, though. In this corpus the block is
**33 tokens at p50 and 73 at p90** (391 max) against **14** for the tool
description, and it contains only **2.5 distinct property names** per tool on
average — the rest is the natural-language `description` attached to each
property, i.e. per-field prose that the dense vector already has once. So
`benchmarks/run_params.ts` builds three documents that differ only in that
block and measures each half separately:

- `full` — Pi's document, property names *and* their descriptions (the shipped text)
- `names` — property names only, recursively, no per-property descriptions
- `capped` — the first 40 parameter tokens, i.e. keep the block but shrink it

The third is the actual "keep the parameters but stop letting them eat the
embedding" proposal; the first two are the diagnosis that decides whether it
can work. Gold coverage of the lexical list separates them further:

| FTS document | Gold in the top 64 | Lost vs full | Gained vs full |
|---|---|---|---|
| full (shipped) | 1,610 | — | — |
| property names only | 1,570 | 53 | 13 |
| first 40 parameter tokens | 1,611 | 10 | 11 |

| Dense document | FTS document | R@1 | R@4 | R@8 | MRR@8 | ΔR@1 | ΔR@4 |
|---|---|---|---|---|---|---|---|
| full | full (shipped) | 60.8 | 84.0 | 91.0 | 0.7150 | — | — |
| **property names only** | full | **62.3** | **85.9** | 91.1 | 0.7282 | **+1.52 [+0.18,+2.98]** | **+1.93 [+0.82,+2.98]** |
| first 40 tokens | full | 61.2 | 83.9 | 91.0 | 0.7183 | +0.47 [−0.41,1.46] | −0.12 [−0.94,0.70] |
| property names only | names only | 59.3 | 83.4 | 89.5 | 0.7029 | −1.46 [−3.45,+0.64] | −0.58 [−2.11,0.99] |
| first 40 tokens | first 40 tokens | 60.5 | 83.5 | 90.9 | 0.7118 | −0.23 [−1.46,0.99] | −0.47 [−1.46,0.47] |
| full 0.20 + names 0.40 | full 0.40 | **62.8** | **85.7** | **91.5** | **0.7315** | **+2.05 [+0.88,+3.27]** | **+1.70 [+0.58,+2.81]** |

Each channel alone, same pool, for reference:

| Document | Dense alone (R@1/4/8) | FTS alone (R@1/4/8) |
|---|---|---|
| full | 50.1 / 75.3 / 84.9 | 51.9 / 76.4 / 84.0 |
| property names only | **53.3 / 77.8 / 85.8** | 48.1 / 70.0 / 78.1 |
| first 40 parameter tokens | 51.8 / 75.8 / 85.8 | 51.1 / 74.3 / 82.4 |

**It is not length, it is content.** If the parameter block were simply too
long, truncating it to 40 tokens — barely above the 33-token median, well below
the 73-token p90 — would recover most of the gain. It does not: the dense
channel alone moves 50.1 → 51.8 (versus 53.3 for names only), and fused it is
+0.47pp R@1 with R@4 flat. What the tail contains is not padding but *more
prose*, so cutting it changes little; removing the per-property `description`
strings changes everything.

**The two channels split the block between them, exactly as §5.1 predicted.**
Names-only is worth +3.2pp R@1 on the dense side (50.1 → 53.3) and −3.8pp on the
lexical side (51.9 → 48.1); put names-only on both and the ranker loses 1.5pp
R@8, because 53 queries reach the gold through property *descriptions* that no
longer exist. A property name is one token that means one thing — good input for
a vector average, an exact anchor for BM25. A property description is a sentence
that means what the tool description already said — noise for the average,
still useful for term matching.

**The parity-safe way to buy it is 0.20 / 0.40 / 0.40.** Keep Pi's document on
both channels (so §4 still holds byte for byte) and add the names-only vector as
a third list: dense_full 0.20, dense_names 0.40, FTS_full 0.40. That is
62.8 / 85.7 / **91.5** with MRR 0.7315 — **+2.05pp R@1 [+0.88,+3.27] and +1.70pp
R@4 [+0.58,+2.81]**, and the only second-view configuration in this report whose
R@8 does not go negative. The weight curve is single-peaked, not monotone in the
names share: 0.30/0.30/0.40 → 62.3, 0.25/0.45/0.30 → 62.5, **0.20/0.40/0.40 →
62.8**, 0.15/0.45/0.40 → 62.7, 0.10/0.50/0.40 → 62.5, so 0.20 is an interior
optimum rather than the edge of the grid.

Cost and caveat, in that order. The cost is now measured on the shipped layout
rather than estimated. Both views live in **one** collection with two vector
fields (`src/zvec-index.ts`), so the store holds one copy of the text and the one
query vector is reused for both `querySync` calls; what is left is one extra ANN
lookup per query. On disk the second field is **+804 KB, 7,648 → 8,452 KB
(1.11×)**: the two index files are 2.99 MB each against 5.17 MB for the single
field, so it is cheaper than duplicating 1,094 × 384 fp32 vectors (1.68 MB) would
suggest. Build time goes up — one `embedFn` call over 2N strings, 2,188
vectors: 89 s against ~63 s for the same corpus earlier in this session, 80.7 →
91.1 s side by side in §6 — and the extra ANN lookup is at or below the noise
floor: the `run_retrieval` run that produced these recall numbers saw 13.8 → 15.2
ms p50, while the dedicated sweep in §6 shows the sign flipping (+1.85 ms at 200
tools, −1.07 at 500, −0.83 at 1,094).

The ablation paid more than that — a second `ZvecToolIndex` is 4.5 MB
(7.5 → 12.0 MB) plus a second query embedding — which is why the three weights
were picked in the harness and then re-measured through the shipped
`openOrBuild` + `search()` path. `run_params.ts` opens a `pi-two-views` store from
the production documents, asserts `buildNameDocument === namesView` for all 1,094
tools first, and reproduces **62.8 / 85.7 / 91.5 with MRR 0.7315 — identical to
the ablation row to the last digit**, so the shipped code and the table above are
the same system, not a cousin of it.

The caveat is that the three weights were chosen on the same 1,710 queries used
to report the delta — eight points were swept and the best reported — so the
honest expectation for held-out queries is below +2.05pp; the *direction* is
supported by the single-channel rows (which involve no weight at all) and by the
names-only substitution reaching 62.3 / 85.9 with the shipped 0.5/0.5 fusion
untouched. **It is shipped as the default in v3**; `PI_TOOLS_SEARCH_NAME_VIEW=0` restores the
single view (0.5/0.5, 60.8 / 84.0 / 91.0) and re-indexes, because the collection
schema follows the documents.

### 5.3 The same ranker with a stronger embedder

Every row above holds the embedder fixed at the local 384-d multilingual MiniLM
and moves something else. This one moves the embedder: same documents, same three
lists, same pool 64, dense vectors from Bailian's `qwen3.7-text-embedding`
(1024-d) instead of the local model (`benchmarks/results/qwen_embedder.json`).
The query stays on the machine in every other section; here it goes over the
network, which is the point of the experiment and the reason for the last
paragraph.

| dense vectors | fusion weights | R@1 | R@4 | R@8 | MRR@8 |
|---|---|---|---|---|---|
| local MiniLM 384-d (control column) | 0.20 / 0.40 / 0.40 | 62.8 | 85.7 | 91.5 | 0.7315 |
| qwen 1024-d | 0.20 / 0.40 / 0.40 | 67.7 | 89.1 | 95.0 | 0.7766 |
| qwen + query instruction | 0.20 / 0.40 / 0.40 | 69.9 | 93.0 | 96.4 | 0.8034 |
| qwen + instruction | 0.50 / 0.25 / 0.25 | 73.5 | 93.7 | 96.7 | 0.8278 |
| qwen + instruction | 0.60 / 0.20 / 0.20 | 73.6 | 93.5 | 96.8 | 0.8290 |
| **qwen + instruction** | **0.70 / 0.15 / 0.15** | **74.6** | **93.5** | **97.1** | **0.8333** |
| qwen + instruction | 0.85 / 0.075 / 0.075 | 74.4 | 93.3 | 96.9 | 0.8313 |
| qwen + instruction | 1 / 0 / 0 (full view only) | 73.5 | 92.7 | 96.6 | 0.8253 |
| qwen + instruction | 0 / 1 / 0 (name view only) | 72.0 | 91.2 | 96.3 | 0.8103 |

Every row above puts the task sentence on the **whole query string**, which is how
the harness first spelled it; the shipped code puts it on the dense side only and
scores **74.8 / 93.5 / 97.1, MRR 0.8348** (§5.4).

Paired against the 384-d MiniLM row, the peak is **+11.75pp R@1 [+9.71, +13.86],
+7.78pp R@4 [+6.37, +9.30], +5.61pp R@8 [+4.50, +6.78], MRR +0.1018** (the
shipped dense-only form: **+11.99pp R@1 [+9.94, +14.09], MRR +0.1033**); against
the installed Pi BM25 it is +22.16pp R@1 [+19.71, +24.62]. The failures §5 called
unreachable — "only a better embedding model (or query expansion) reaches" them —
were partly reachable: the hardest slice, `live_simple`, goes 36.0 → 51.9 R@1,
and `live_multiple` 63.7 → 77.2.

Three things move independently, and it is worth keeping them apart:

- **The model alone is worth +4.9pp R@1** (62.8 → 67.7) with no other change. The
  largest gain is R@8, +3.5pp: fewer questions fall off the end entirely.
- **The instruction is worth another +2.2pp R@1, +3.9pp R@4** (67.7 → 69.9).
  Qwen's embedding models are instruction-aware — `Instruct: …\nQuery: …` on the
  query side, plain documents — and at R@4 the gain is bigger than the model swap
  itself, which says the query and the tool text were not in the same space.
- **The weights re-fit** once dense stops being the weak channel: +4.7pp R@1 from
  0.20 to 0.70 dense share. The 0.20/0.40/0.40 split was chosen because MiniLM's
  dense list was the noisier of the three; with a 1024-d embedder the *name view
  alone* scores 72.0 / 91.2 — better than the shipped configuration's three-list
  form — and the two dense views together carry most of the row.

Two limits worth recording. **2048-d buys nothing**: 69.6 at the shipped weights
and 73.8 at 0.50 dense, against 69.9 and 73.5 at 1024-d, for a store of 25.1 MB
instead of 15.2 MB (`qwen_2048.json`). And the weight peak is flat between 0.70
and 0.85 — the paired difference is −0.12pp R@1 [−0.94, +0.70] — so 0.70 is a
plateau, not a tuned optimum; 0.50 and 0.60 are ~1pp below it, and both dense
views are needed (full-view only is −1.05pp, name-view only −2.6pp).

**It ships as an option, not as the default.** What it costs is the reason: one
HTTP round trip per query, measured at p50 121 ms / p95 170 ms (n = 20
single-text requests) against 12–15 ms of local CPU, plus an API key and the tool
schemas leaving the machine on every index build. The store is +4.9 MB (10,576 →
15,568 KB) and the build is *faster* — 18.5 s for 2,188 vectors in 110 requests
against 89 s of local CPU. The quality is real; the shape is wrong for a default
that has to work offline, without a key, and without shipping a customer's tool
catalogue to a third party.

So `PI_TOOLS_SEARCH_EMBEDDER=bailian` + `BAILIAN_API_KEY` select it, and the backend brings
the three things that were fitted together: the embedder, the query instruction
and the 0.70/0.15/0.15 weights. A missing key or an unreachable endpoint logs one
line and keeps the local model, and a remote index that fails to build rebuilds
locally under its own signature rather than dropping the dense channel. The two
stores never collide: the remote model id is `bailian:<model>@<dim>`, which is
what the corpus signature mixes in.

`benchmarks/bailian-embedder.ts` is now a thin adapter over the shipped client
(`src/remote-embedder.ts`) — same batching, retries, per-call deduplication and
normalization — so the rows above describe the code that runs, not a copy of it.

### 5.4 The instruction belongs on the query, on the dense side only

Shipping the instruction as "prepend it to the query" would put `Instruct: …`
into the full-text query too, where *instruct*, *request* and *query* match
nothing useful and dilute BM25. The shipped code prepends it on the dense side
only (`queryPrefix` in `IndexBuildOptions`; `queryDense` embeds the prefixed
text, the FTS channel sees the raw query). That is one field in one request body,
so it was measured rather than argued — same 1,710 queries, same stores, one
change (`benchmarks/results/qwen_prefix.json`):

| query text | dense / names / lexical | R@1 | R@4 | R@8 | MRR@8 |
|---|---|---|---|---|---|
| instruction on the whole query | 0.70 / 0.15 / 0.15 | 74.62 | 93.39 | 97.13 | 0.8335 |
| **instruction on the dense side only (shipped)** | **0.70 / 0.15 / 0.15** | **74.80** | **93.45** | **97.13** | **0.8348** |
| dense-side instruction, v3's local weights | 0.20 / 0.40 / 0.40 | 70.53 | 92.69 | 96.61 | 0.8065 |

Paired per query, dense-only is +0.18pp R@1 [−0.58, +0.94], +0.06pp R@4
[−0.35, +0.47], 0.00pp R@8 [−0.29, +0.29] and +0.0013 MRR [−0.0028, +0.0054]: a
difference this corpus cannot resolve, so the choice rests on the mechanism (do
not feed instruction words to a BM25 index) rather than on the point estimate. The
third row is why the weights travel with the backend instead of with the ranker:
a user who turns the remote embedder on and leaves the local 0.20/0.40/0.40 in
place gives back 4.3pp R@1. `PI_TOOLS_SEARCH_NAME_VIEW=0` and explicit `weights` still
override, for anyone who wants to re-run that ablation.

### 5.5 Five local models, and what "better embedder" costs offline

§5.3 answered the question with a model that only exists behind an API. This is
the offline version: of the five models the extension can load on this machine,
which one should ship, and does the answer survive a change of fusion weights?
Same documents, same two dense views, same pool 64, 1,710 queries, paired per
query (`benchmarks/results/models_results.json`, plus `bekko_results.json` for
the INT8 rows, measured through the same `openIndex` and the same `bm25_pi`
baseline).

| dense vectors | dim | download | store | build (2,188 vecs) | fusion | R@1 | R@4 | R@8 | MRR@8 | p50 query |
|---|---|---|---|---|---|---|---|---|---|---|
| Pi built-in BM25 | — | — | — | — | — | 52.4 | 74.5 | 81.5 | 0.6256 | 16.9 ms |
| MiniLM (control column) | 384 | 487 MB | 10 MB | 89 s | 0.20/0.40/0.40 | 62.8 | 85.7 | 91.5 | 0.7315 | 11.2 ms |
| MiniLM | 384 | 487 MB | 10 MB | 89 s | 0.70/0.15/0.15 | 57.1 | 80.4 | 88.0 | 0.6782 | 11.3 ms |
| potion-code-16M (static) | 256 | 34 MB | 9.0 MB | **1.0 s** | 0.20/0.40/0.40 | 61.3 | 83.3 | 90.6 | 0.7167 | **2.6 ms** |
| potion-code-16M (static) | 256 | 34 MB | 9.0 MB | 1.0 s | 0.70/0.15/0.15 | 60.4 | 81.8 | 88.8 | 0.7038 | 2.6 ms |
| **Bekko static (INT8, shipped)** | 256 | **57 MB** | 13 MB | 1.1 s | **0.20/0.40/0.40** | **61.5** | **83.7** | **90.8** | **0.7180** | **3.7 ms** |
| Bekko static (INT8) | 256 | 57 MB | 13 MB | 1.1 s | 0.70/0.15/0.15 | 60.2 | 82.7 | 89.8 | 0.7056 | 3.1 ms |
| EmbeddingGemma 300M | 768 | 336 MB | 12 MB | 171 s | 0.20/0.40/0.40 | 65.6 | 88.4 | **93.4** | 0.7583 | 63.2 ms |
| EmbeddingGemma 300M | 768 | 336 MB | 12 MB | 171 s | 0.70/0.15/0.15 | 67.0 | 88.1 | 92.3 | 0.7672 | 63.6 ms |
| Qwen3-Embedding 0.6B | 1024 | 629 MB | 14 MB | 221 s | 0.20/0.40/0.40 | 65.6 | 90.1 | 94.7 | 0.7682 | 52.5 ms |
| **Qwen3-Embedding 0.6B** | 1024 | 629 MB | 14 MB | 221 s | **0.70/0.15/0.15** | **67.4** | 89.5 | **95.0** | **0.7771** | 52.3 ms |

`p50 query` includes embedding the query — one 0.6B forward pass — not just the
index lookup, which is why it is 52 ms and not 12 ms. The build column is one
full index build: 1,094 documents × two dense views.

`download` is every file a fresh `EMBED_MODEL=<alias>` install pulls, in decimal
MB. It is not the size of the cache directories on the machine that ran this:
those also hold the fp32, fp16 and q4 exports of the two large repos, so `du -sh`
reports 2.2 GB and 3.9 GB for models whose `q8` build is 336 MB and 629 MB. File
by file:

| model | what the download contains | total |
|---|---|---|
| MiniLM (fp32) | `onnx/model.onnx` 470,268,510 B + `tokenizer.json` 17,082,913 B | 487 MB |
| potion-code-16M (fp16 table) | `model.safetensors` 32,490,072 B + `tokenizer.json` 1,024,340 B | 34 MB |
| Bekko static (INT8) | `onnx/model_int8_dim256.onnx` 52,000,965 B + `tokenizer.json` 5,104,874 B | 57 MB |
| EmbeddingGemma 300M (q8) | `onnx/model_quantized.onnx` 567,874 B + `.onnx_data` 308,890,624 B + tokenizer files 26,171,811 B | 336 MB |
| Qwen3 0.6B (q8) | `onnx/model_quantized.onnx` 613,527,631 B + tokenizer files 15,889,256 B | 629 MB |

Bekko's 57 MB is the whole model: the card describes a 1024-d table, and this
file is its 256-d Matryoshka cut, which is what makes it a quarter the size of
the fp16 table at the same width. The two large repos are 92% weights and 8%
tokenizer — Gemma's tokenizer is 26 MB of that 336 MB because it ships both
`tokenizer.json` and a SentencePiece model — which is why "300M parameters at
INT8" does not land at 300 MB.

Each model appears twice, and the two rows are **one model measured at two
splits**, not two models: they share the store, the vectors and the build. Fusion
weights are a query-time decision and do not enter the store key, so the pair is
a single-variable experiment — only the three numbers that combine the channels
change.

**Against the 384-d MiniLM row, paired per query** (same weights, 0.20/0.40/0.40):

| model | ΔR@1 | ΔR@4 | ΔR@8 |
|---|---|---|---|
| Qwen3 0.6B | **+2.81 [+0.99, +4.74]** | **+4.39 [+3.10, +5.73]** | **+3.27 [+2.28, +4.44]** |
| EmbeddingGemma 300M | **+2.81 [+1.11, +4.45]** | **+2.75 [+1.34, +4.15]** | **+1.93 [+0.76, +3.10]** |
| potion-code-16M | −1.46 [−3.33, +0.47] | **−2.34 [−3.86, −0.82]** | −0.88 [−2.05, +0.35] |
| Bekko static INT8 | −1.29 [−3.10, +0.58] | **−1.93 [−3.39, −0.47]** | −0.70 [−1.93, +0.53] |

Both 768-d and 1024-d models beat the 384-d MiniLM on every k with a CI that
excludes zero, and neither is close to the remote row (74.8 R@1): the local Qwen3
is the same *family* as `qwen3.7-text-embedding`, smaller and q8-quantized, and
that is worth about 7pp R@1.

**The two 256-d static models lose the middle of the list and nothing else.**
potion-code is 2.34pp down at R@4 [−3.86, −0.82] and inside the noise at R@1 and
R@8; Bekko has the same shape, −1.93pp at R@4 [−3.39, −0.47] with R@1 and R@8
crossing zero. What they buy is footprint. potion is 34 MB of float16 weights and
a 1.0 s build, Bekko 57 MB and 1.1 s, against 487 MB and 89 s for MiniLM, and
both answer a query in 3-4 ms instead of 11. R@4 is the metric that
decides whether the right tool sits inside the window the model reads, so ~2pp is
the honest price of dropping the transformer.

**The weight split does not travel with the model.** Measured the other way
round — 0.20/0.40/0.40 minus 0.70/0.15/0.15, positive meaning the shipped split
wins:

| model | ΔR@1 | ΔR@4 | ΔR@8 |
|---|---|---|---|
| MiniLM | **+5.73 [+4.21, +7.43]** | **+5.32 [+4.15, +6.55]** | **+3.51 [+2.46, +4.50]** |
| potion-code-16M | +0.99 [−0.41, +2.40] | **+1.52 [+0.53, +2.57]** | **+1.75 [+0.94, +2.57]** |
| Bekko static INT8 | +1.29 [−0.18, +2.75] | +0.99 [−0.12, +2.16] | +0.94 [+0.00, +1.87] |
| EmbeddingGemma 300M | −1.35 [−2.75, +0.12] | +0.29 [−0.53, +1.11] | **+1.11 [+0.41, +1.81]** |
| Qwen3 0.6B | **−1.81 [−3.51, −0.18]** | +0.53 [−0.47, +1.52] | −0.23 [−0.99, +0.53] |

Read the sign per column, not per row: for MiniLM and potion the low dense share
is worth several pp of R@8 (+3.51 and +1.75, both excluding zero); Bekko sits
with them (+0.94 [0.00, +1.87] and nothing at R@1 either way); for Gemma the
dense share earns nothing measurable at R@1 (−1.35 [−2.75, +0.12]) and costs
1.11pp R@8; for Qwen3 it is the other way round — 0.70 buys 1.81pp R@1
[+0.18, +3.51] and costs nothing measurable at R@4 or R@8.

That is the whole argument for `WEIGHTS_BY_MODEL` in `src/backend.ts`: exactly one
entry — Qwen3 at 0.70/0.15/0.15 — because it is the only case where the other
split is better on a metric and not worse on one. Everything else keeps
0.20/0.40/0.40 and the default weights do not move; Bekko included, where 0.70 would
buy nothing at the head and give back 0.94pp R@8.

**It ships as configuration, not as a fork.** All five models come from the same
ranker through the model registry in `src/model.ts`: a spec carries the repo id,
the width, the pooling, the quantization, the batch size and two prefixes, and
`src/backend.ts` turns that spec into `embedFn` / `modelId` / `queryPrefix` /
`docPrefix` / weights. Three are transformers.js pipelines; potion has no ONNX
graph and no entry in transformers.js's architecture table, so `src/model2vec.ts`
reads `model.safetensors` directly (8-byte header length, JSON header, float16
rows), tokenizes with `@huggingface/tokenizers` — the same pure-JS implementation
the pipeline uses — and does the whole forward pass as a row average. Bekko is the
same model with its forward pass *shipped as* a graph: `onnx/model_int8_dim256.onnx`
takes `input_ids` and `attention_mask` and returns `sentence_embedding`, already
pooled, so `src/static-onnx.ts` opens it with onnxruntime and only has to
L2-normalize. transformers.js cannot load that repo at all — there is no
`config.json` to map an architecture from, and the per-dimension filename is not
one it looks for. Gemma's document prompt enters the store *key*, not just the
text, so a store built with the prefix can never be opened without it (§5.4 is the
same argument on the query side).

Two limits. The document prompt for Gemma is applied as the model card specifies
and is **not ablated here** — no row isolates what it is worth, only that the
model card and §5.4's query-side experiment say an asymmetric model wants both
halves. And these are single-run latencies on a machine that was doing other
work; the p50 column is good to ±10%, which is enough to separate 2.6 ms from
63 ms and not enough to separate 52 from 63.

**A third limit is not in the table at all: this benchmark is English.** The
smoke fixture's three Chinese queries — the same tool set, the same ranker —
top-1 correctly for MiniLM, Gemma, Qwen3 **and Bekko** (7/7 on the whole fixture,
the three Chinese queries included: `send_email` 0.213, `get_weather` 0.232,
`archive_conversation` 0.277), and **not once for potion** (4/7): its
`[63457, 256]` table is potion-code's, so a Chinese character tokenizes to ids
the table has no rows for, the mean collapses toward zero, and the query ranks
by whatever survives normalization. That is not a regression to tune away, it is
what a static English code model is, and Bekko is the counter-example at the same
width — 200k vocabularies over 40 languages, which is what a 57 MB model has to
spend its bytes on instead of a code corpus. Gemma is the strongest of the five
here (gold scores 0.71 / 0.76 / 0.77 against MiniLM's 0.36 / 0.51 / 0.24 and
Bekko's 0.21 / 0.23 / 0.28), so "non-English users should look at
`EMBED_MODEL=gemma`" is a defensible recommendation even though BFCL cannot price
it; `EMBED_MODEL=bekko` is the one that keeps Chinese working at a tenth of the
download.

**The default is the 256-d Bekko static table.** Not because it scores best — it
does not — and not because it is the cheapest: potion is 23 MB smaller. It is
where the curve flattens. Against the 384-d MiniLM it replaces it is inside the
noise at R@1 (−1.29 [−3.10, +0.58]) and R@8 (−0.70 [−1.93, +0.53]), paying
1.93pp of R@4 (−1.93 [−3.39, −0.47]) — for 57 MB instead of 487 MB, a 1.1 s index
build instead of 89 s, 3.7 ms per query instead of 11, and a 200k-token
vocabulary over 40 languages, so a Chinese question lands on rows the table
actually has. That last part is what rules potion out as the default: it is the
same shape of model at a third of the download, and its English-only code corpus
tokenizes Chinese into ids it has no rows for (the paragraph above, 4/7).

What the default does *not* buy is the last 2pp. `EMBED_MODEL=minilm` is the row
to take when 1.93pp of R@4 is worth 487 MB and a one-minute first search; `gemma`
(336 MB, 63 ms) and `qwen3` (629 MB, 52 ms) are the two that beat the new default
by more than its own noise; and the remote `bailian` backend is the accuracy
ceiling at 74.8 R@1, at §7's price.

### Why the baseline is whatever Pi is installed

§5 imports the installed package rather than a copy of any ranker: both halves —
`Bm25Ranker` and `createToolSearchDocument` — come out of `node_modules`, so a
delta describes what a user gets on the version they have, not a migration
nobody is making. Pi's two halves are easy to get subtly wrong when re-typed by
hand: the ranker sorts exact-name matches first, then by how many query terms a
document covers, then by BM25 score, and the builder deliberately keeps the tool
name out of the text. A local copy is a second implementation to keep in sync,
not a safety net. The table above is the only baseline in the report.

The fragility is worth stating plainly: a Pi upgrade can move these deltas
without this extension changing at all. That is the correct trade. The
alternative — pinning a copy of a ranker — would give a stable number about
software that is no longer running.

The same rule holds for the e2e harness, which shells out to a real `pi` instead
of importing it: `PI_BIN` chooses the binary and each result file records
`meta.pi_version`. The full-scale run in §7 was made that way, every arm on one
binary, so a gap between the arms cannot come from the harness launching one
build while §5 imported another.

## 6. Selection latency vs tool count

Same 200 questions, same corpus subsets; the zvec side **includes query
embedding** and asks for the shipped 64-candidate pool (i.e. the real cost of
one `tool_search` call):

| Tools | BM25 p50 / p95 (ms) | zvec one dense view | zvec two dense views (shipped) | Index build (1v / 2v) |
|---|---|---|---|---|
| 10 | 0.34 / 1.41 | 12.98 / 33.79 | 11.53 / 23.21 | 4.2 s / 2.9 s |
| 50 | 0.69 / 1.40 | 13.07 / 41.88 | 9.80 / 20.43 | 3.0 s / 4.8 s |
| 100 | 1.83 / 4.29 | 12.17 / 29.51 | 11.17 / 25.42 | 5.6 s / 9.0 s |
| 200 | 3.61 / 5.57 | 8.62 / 14.85 | 10.47 / 20.51 | 14.9 s / 15.3 s |
| 500 | 8.59 / 10.97 | 12.23 / 60.91 | 13.30 / 26.61 | 28.9 s / 40.6 s |
| 1,094 | 20.80 / 44.34 | 13.10 / 26.00 | 12.27 / 22.88 | 80.7 s / 91.1 s |

- BM25 grows linearly (0.34 → 20.80 ms, ~61×) because Pi re-tokenizes every
  document on each query; zvec is roughly constant (the query embedding and one
  FTS lookup are a fixed cost), so the **crossover is around ~400–500 tools**.
  At 1,094 tools the p50 gap is ~1.7× and the tail falls the other way
  (22.9 vs 44.3 ms p95), though this machine's spread is wide enough that only
  the p50 ratio is worth quoting.
- **The second dense view is not measurably slower at query time.** Its extra
  ANN lookup sits at or below the noise floor at every size: 12.27 vs 13.10 ms p50
  at 1,094 tools, 13.30 vs 12.23 at 500 — the sign flips, so the cost is smaller
  than what this harness resolves (~1 ms). It is not free at build time: one
  `embedFn` call over 2N strings, 80.7 → 91.1 s for 1,094 tools (+13%, and ±30%
  between runs of this same script — read the ratio, not the absolute).
- Index build is one-time; afterwards it is served from the disk cache
  (`origin: cached`).
- **To be fair:** at the common MCP scale of 40–100 tools, BM25 search is still
  faster (5–20×); but both are ~1–13 ms and neither is a bottleneck next to a
  model call (seconds).
- These latencies move ~10% between runs on this machine — the 200-tool row is
  visibly noisier than the 500-tool one — so read the shape (linear vs flat),
  not the individual cells.

## 7. End-to-end accuracy (real model)

### The token trade (40 tools × 12 questions)

Real Pi sessions (`pi --mode json`, a single frontier chat model, stubbed tools,
counting only "which tool the model picked"):

| Config | Accuracy | Calls `tool_search` | Mean tokens / request | Wall clock |
|---|---|---|---|---|
| A: declare all 40 tools | 12/12 | — | 7,099 | 8.0 s |
| B: 40 tools deferred + `tool_search` | 11/12 (12/12 previous run) | 11/12 | **1,682** | 13.6 s |

- Every B question calls `tool_search` first; the extension reliably activates
  and loads the correct tool in one call. The one miss was the model answering in
  plain text without calling any tool (`calls=[]`) — not a retrieval failure.
- **Cost:** one extra round trip, wall clock 8.0 s → 13.6 s. It saves tokens but
  spends time — the inherent trade-off of deferred loading (the built-in BM25
  version pays the same extra round trip).
- At 40 tools the two rankers' retrieval results are nearly identical, so this
  experiment does **not** demonstrate retrieval quality; it demonstrates that
  "on-demand loading saves tokens without dropping accuracy". Retrieval quality
  is §5 (1,094 tools).

This table predates the harness writing `meta.pi_version`, so the binary is
whatever `pi` PATH pointed at that day. That does not affect what the rows say:
A declares everything, B runs this extension's own ranker, and neither row
compares BM25 implementations. The catalogue-scale run below is the section
where the version matters, and it is pinned.

### Accuracy at catalogue scale (1,093 tools × 1,710 questions)

Forty tools cannot show ranking quality: loading 8 of 40 covers a fifth of the
catalogue, which is why the two rankers above agree almost perfectly. The same
instrument run at the size of a real MCP install — every BFCL v3 question, the
whole catalogue, all arms on **one** Pi binary (1.5.0, pinned with `PI_BIN` and
recorded in `meta.pi_version`), and 12 sessions in flight — 8 for the local Qwen3
arm, which carries a 0.6B model per process in 36 GB.

The comparison is five arms, one variable per arm. All five rank **the same
text** — the `query` argument the model writes to `tool_search`, which is the
only text the built-in BM25 can rank — so no row is credited with a different
query. What changes down the table is the ranker: Pi's BM25, then this extension
with a local 256-d Bekko table (the default), with the 256-d potion-code table
that needs no native runtime, with a local Qwen3-Embedding 0.6B q8, and with the
remote `qwen3.7-text-embedding` over `bailian`.

| Arm | Accuracy | Retrieval hit | Picked right after a hit | Mean prompt tokens | Wall / question | `tool_search` p50 |
|---|---|---|---|---|---|---|
| Built-in BM25 | 75.2% [73.1, 77.2] | 85.8% | 87.7% | 7,378 | **15.4 s** | 34 ms |
| zvec (default: local Bekko INT8) | 81.9% [80.0, 83.6] | 93.5% | 87.5% | 7,328 | 14.9 s | 447 ms |
| zvec (potion-code 16M; no native runtime) | 81.3% [79.4, 83.1] | 94.7% | 85.8% | 7,319 | 13.6 s | 746 ms |
| zvec (local Qwen3 0.6B q8) | 82.3% [80.4, 84.0] | 95.8% | 85.9% | **7,255** | 16.4 s | 1,365 ms |
| zvec (remote `qwen3.7-text-embedding`) | **82.8%** [80.9, 84.5] | **97.6%** | 84.8% | 7,297 | 15.2 s | **352 ms** |

Paired over the same 1,710 questions (bootstrap 2,000), all four ranker arms
against BM25 — and every one of them wins both columns. Accuracy and retrieval:
Bekko **+6.7pp** [+5.0, +8.4] (173 wins / 59 losses) and **+7.7pp** (161 / 29);
potion **+6.1pp** [+4.4, +7.7] (165 / 61) and **+9.0pp** (179 / 26); local Qwen3
**+7.1pp** [+5.3, +8.9] (189 / 68) and **+10.0pp** (204 / 33); remote **+7.5pp**
[+5.9, +9.2] (185 / 56) and **+11.8pp** (212 / 10). Prompt tokens: −50, −59, −124
and −81 per question. Wall clock: potion is 1.8 s and Bekko 0.5 s *faster* per
question, the remote arm 0.2 s faster; local Qwen3 1.0 s slower — the per-process
model load (local Qwen3 section below), not the rank.

The potion row prices the runtime rather than the model. It is the same 256-d
static shape as Bekko, read out of a `safetensors` file by plain JavaScript
instead of an ONNX graph run by `onnxruntime-node`, so the 307.6 MB native runtime
is not installed at all. Against Bekko it is **−0.6pp** of accuracy [−1.9, +0.7]
(60 wins / 70 losses) — inside the noise, and the same sign as §5.5's offline
R@1 (61.3 against 61.5) — while its hit rate reads +1.2pp [+0.1, +2.3] (58 / 37),
the opposite sign to §5.5's R@8 gap and small enough that the online column is
measuring the model's own querying, not the table. What the runtime does buy is
the vocabulary: potion is English-only, so a Chinese query has nothing to look
up. Dropping it costs no measurable score on an English benchmark.

The remote row is the other comparison that isolates the embedding table: it
runs the same two-view shape as Bekko, so the only variable is where the vectors
come from. Its accuracy edge over Bekko is **+0.9pp** [−0.6, +2.3] (85 wins / 70
losses) — inside this sample's ±1.2pp — while 4.1pp of retrieval hit [+3.0, +5.2]
(81 / 11) is not. That is §5.4's trade seen end to end, paid in a round trip and
an API key.

| Arm | live_multiple (1,052) | live_simple (258) | simple (400) |
|---|---|---|---|
| Built-in BM25 | 79.6% / 89.5% | 55.8% / 72.9% | 76.2% / 84.2% |
| zvec (local Bekko) | 84.4% / 94.7% | 62.0% / 82.2% | 88.0% / 97.8% |
| zvec (potion-code) | 84.3% / 96.0% | 59.3% / 86.8% | 87.5% / 96.5% |
| zvec (local Qwen3) | 83.8% / 96.2% | 63.2% / 89.1% | **90.5% / 99.0%** |
| zvec (remote qwen3.7) | 84.7% / 98.1% | 64.3% / 91.9% | 89.5% / **100.0%** |

Three things this table is not:

- **`retrieval_hit` is not R@8.** It asks whether the gold tool appeared in
  anything `tool_search` loaded during the session. Replaying the run's own first
  search over the same documents reproduces the offline baseline exactly, then
  adds two things the offline bench cannot see:

  | Cell (BM25 arm) | Hit |
  |---|---|
  | Offline setup: the dataset's question, k = 8 | 81.6% |
  | …with the model's own search query | **83.5%** |
  | …with its limit (its own k never changed a cell) | 83.5% |
  | …union over the 95 sessions that searched twice or more | **86.0%** |
  | ÷ all 1,710 rows (5 never searched at all) | **85.8%** |

  So 1.9pp is the model rewriting the question into a short, tool-shaped query
  before it searches — and that rewrite is not free: on `simple` it *loses* 11.4pp
  (93.5% → 82.1%), because there the question's own wording already is the tool's
  vocabulary. The other 2.5pp is retrying: 95 sessions search two to five times
  and the union of what came back is what the model can pick from. Both arms get
  the same two effects, so the delta is unaffected; the absolute number is not
  comparable to §5.

  All five arms read that same text, so the +1.9pp of rewrite and +2.5pp of
  retrying apply to every column and the deltas are unaffected. What is not
  comparable to §5 is the absolute hit rate: §5 is one shot at k = 8 on the
  dataset's question, this is the union of everything the model searched for.
- **A handful of questions never call `tool_search`** — 5 of 1,710 on the BM25
  arm, 7 on local Qwen3, 7 on potion, 3 on Bekko and none on the remote arm —
  because the model answers in plain text.
  Those count as misses in both columns. Re-running them reproduces the
  behaviour, so they are model behaviour, not harness flake.
- **Wall clock is 12 sessions deep**, not one. What it measures now is
  contention plus the provider round trip, not retrieval: a `tool_search` costs
  34 ms on BM25, 0.35 s on the remote endpoint, 0.45 s on Bekko, 0.75 s on
  potion and 1.37 s on local Qwen3; p95 is 47 ms, 1.04 s, 1.11 s, 1.43 s and
  2.58 s.
  One Bekko row spent 18.4 s inside the call against a p99 of 2.0 s — read that
  as contention at 12 sessions, not ranking. The whole 15–16 s per question is
  the agent's own turns; Qwen3's extra 1.0 s is the per-process model load. An
  earlier version of this table read 20.8 s and 34.0 s here; that gap was the
  harness, not the ranker (§7.1).

### 7.1 A store per process, built once

The 20.8 s / 34.0 s in the previous version of this table were not search cost,
and the median was never that high (12.9 s / 13.3 s). They were a self-inflicted
stall: `run_e2e.py` gave every session the same `PI_TOOLS_SEARCH_DIR`, and
`slot = index % jobs` only spreads rows evenly — it does not stop two `pi`
processes from holding the same directory at the same moment. When the second
`ZVecOpen` failed, the recovery path did `rmSync` + re-embed 2,186 vectors, and
the directory it deleted was one another process was reading.

That cost 218 of 1,710 rows (12.8%) on the remote arm and 195 (11.4%) on the
local arm 34–47 s **each**: 93% of the old 5.8 s mean search time, and the whole
reason the local arm looked like 34 s per question. With eight 0.6B models
loading at once the same rows also crowded each other, which is why `tool_search`
p95 read 42 s instead of 1.6 s.

Two changes, both in the harness rather than the extension:

1. `--prepare-only` builds each arm's store in its own pass and exits. The 399 s
   local build is paid once, by a call that is not part of the 1,710 rows.
2. A slot pool hands each in-flight row an exclusive worker directory and takes
   it back when the row finishes. `index % jobs` becomes a scheduling choice, not
   a correctness assumption.

After that, search p50 settles at 34 ms (BM25), 447 ms (Bekko), 746 ms (potion),
352 ms (remote) and 1,365 ms (local Qwen3), p95 at 47 ms / 1.04 s / 1.43 s /
1.11 s / 2.58 s. What is still above 5 s is 10 rows of 1,710 on Bekko and 8 on
local Qwen3, all with 12 sessions in flight; potion's worst row is 3.1 s and the
remote arm's 3.3 s. Every number in §7 comes from one file,
`results/e2e_results_bfcl_v3.json` — 8,550 rows, five arms: the four ranker arms
in one pass, and potion added later at the same 12 sessions, on the same binary
and the same chat model — so the columns are comparable row for row.

The table is one draw. Re-running the same harness and stores on Node 22.19.0
moved the five arms by at most 1.1pp, and the rows say why that is not a
regression: the chat model wrote a different `tool_search` query on 85–92% of
them, while the rows that happened to repeat the same query return the same
hits. That is sampling, not the runtime, so the table stays on one pass instead
of averaging two.

### Local Qwen3: 6.6 min to build, 1.0 s for a session's first search

`zveclocalqwen` swaps the dense side for
`onnx-community/Qwen3-Embedding-0.6B-ONNX` (1024-d, q8) and keeps the rest:
0.70/0.15/0.15, the model's own `tool_search` query as the ranking text, the same
two views. No API key, and no tool description leaves the machine.

What that costs, measured on this laptop (11 cores, no GPU):

| | Remote `qwen3.7-text-embedding` | Local Qwen3 0.6B (q8) |
|---|---|---|
| Index build, 1,093 tools × 2 views | served remotely | **399 s**, once (`--prepare-only`) |
| Store on disk | — | 20 MB |
| First call in a fresh `pi` process | 0.35 s | **1.0 s** p50, 1.6 s p95 |
| Later call, same session | 0.35 s | 0.05–0.1 s |
| Row wall, whole catalogue | 15.2 s (12 sessions) | 15.2 s (8 sessions) |

The 1.0 s is a per-process bill, not a per-call one. A query through a warm 0.6B
session is 41 ms, 72 ms for both views; the first call in a fresh process adds
about a second of model load and then opening the store. `run_e2e.py` starts one
`pi` process per question, so every row pays it — and with eight rows in flight
part of that second is the other seven processes. Rows that search twice or three
times have the same total as rows that search once (0.93 s / 1.05 s against
1.00 s p50), which is only possible if the later searches are nearly free.

The accuracy table at the top of this section is the other half of the ledger:
82.3% against BM25's 75.2%, 95.8% against 85.8% retrieval. The remote endpoint is
the same comparison one notch up — 82.8% and 97.6%, +0.9pp of accuracy inside the
noise and +4.1pp of retrieval that is not — which is what you would expect from a
0.6B q8 model against a hosted endpoint. The local arm keeps everything on the
machine and hands out no key; its bill arrives as 1.0 s of model load per process
and 20 MB of store instead.

A long-lived session pays the 1.0 s once. The first `tool_search` after an
install also pays the build — 6 min 39 s of embedding before it can answer, on
the same call — which is long enough that `run_e2e.py` grew both a `--timeout`
flag and the `--prepare-only` pass; the default of 300 s is not enough for this
arm. Nothing else on the catalogue path is that expensive: MiniLM builds the
same two views in 91 s.

### The other half: 199 hits the model threw away

§5 can only see what the ranker failed to surface. The end-to-end run sees one
more thing: what the agent did with what it got. Of Bekko's 310 wrong answers,
111 never had the gold in the window and **199 did and picked something else** —
nearly two thirds of the loss happens after retrieval, where no recall metric in
this report can see it.

The misses first, because they are the part a parameter can move. Replaying each
row's own first query against the same 1,093-document store — same embedder, same
fusion weights, no LLM in the loop — gives the gold's true position:

| k | R@1 | R@4 | R@8 | R@12 | R@16 | R@24 |
|---|---|---|---|---|---|---|
| hits | 1,098 | 1,484 | 1,599 | 1,644 | 1,660 | 1,670 |
| share | 64.2% | 86.8% | **93.5%** | 96.1% | **97.1%** | 97.7% |

R@8 lands on 93.5%, the same number the run reports for `retrieval_hit`, so the
replay is measuring what §7 measured. It is a throwaway probe against
`ZvecToolIndex.openOrBuild` — a `node --import tsx` script that reads
`search_queries` out of the run's JSON and asks the index for 24. Reproducing
§7's own number is what makes the tail worth reading, not the script. Where the
111 actually sit:

| Gold's rank on the offline list | Rows |
|---|---|
| 1–8 (in the run's retry union, not in this first query) | 8 |
| **9–16** | **57** |
| 17–24 | 9 |
| below 24 | 34 |

`DEFAULT_TOOL_SEARCH_LIMIT` is 8, and at this catalogue size the window binds
before the ranking does: `limit` 16 puts the gold in front of the model on 97.1%
of questions, +3.6pp. At the arm's own 87.5% pick-after-hit that is at most 2.9pp
of accuracy, and less in practice — rank 9 is a weaker candidate than rank 1 and
gets picked less often. The bill is prompt text, which doubles — and the gain is small here for the
obvious reason: at 1k tools the gold is already inside the top 8 for 93% of
questions.

Of the 111, 76 are recovered by the Qwen3 arm and 46 of those have a gold word
sitting right there in the query — ordering failures, not vocabulary gaps. A
separate 34 do not even make the top 24: "who is park ji sung" wants
`HNA_WQA_search` and summons `park_information`, "career growth" wants
`search_advice` and summons `forest_growth_forecast`. §5 has the catalogue-side
taxonomy for that shape.

The 199 are a different story, and mostly not the ranker's:

- **34 had the gold at rank 1 and chose something else.** These are not
  near-misses; the ranking was right. Namespace clones, where two tools share the
  verb and the description and the dataset answered with one of them:
  `version_api_VersionApi_get_version` at 1 with
  `health_api_HealthApi_get_version` chosen, `get_custom_dashboard` at 1 with
  `CustomDashboardsApi_get_custom_dashboards`, `Hotels_2_BookHouse` at 1 with
  `Hotels_2_SearchHouse`. The Qwen3 arm has 62 of these against Bekko's 34: a
  better ranker puts the right clone at rank 1 more often, which hands the model
  a sharper question rather than an easier one.
- **10 never called a tool.** 7 of them with the gold at rank 1:
  `Payment_1_MakePayment` and `Buses_3_FindBus` both sat first; the model
  searched, read the schema, and answered in prose. Re-running reproduces it, so
  it is a policy decision, not flake.
- **50 chose a tool sharing the gold's first underscore segment** —
  `Media_3_FindMovies` eight times, `current_weather_condition` five,
  `order_food` five. Right family, wrong member.

So the levers buy different things at very different prices. The window reaches
61 more of these questions for one parameter, no new dependency, and a prompt
that doubles. The embedder buys 2.3pp of R@8 for 629 MB and a 1.4 s first search.
The 34 outside the top 24 are the vocabulary ceiling. And the 34 clone picks
are the dataset's own ambiguity — a sharper ranker makes them *more* likely to
surface at rank 1, not less, which is why the Qwen3 arm has 62.

## 8. Ablation: the value is the fusion, not either channel alone

Unless stated otherwise these rows hold the pre-§5 pool (`limit * 2` = 16) fixed, so
that only the ranker configuration varies. Widening the pool to the shipped 64
changes none of the orderings the ablation is about — it only lets the same
weighted sum promote candidates that used to be cut.

- **Dense only** (`zvec_dense`): R@1 −2.28pp, R@4 +0.82pp (neither significant),
  R@8 **+3.33pp [+1.29,+5.38]**. Good semantic generalization, but insensitive to
  exact surface forms like function names; on `live_simple`, R@4 is 51.9% against
  the baseline's 58.9%.
- **FTS only** (`zvec_fts`): R@1 −0.47pp (level), R@4 **+1.87pp**, R@8
  **+2.51pp** against the baseline — and **+1.8pp R@1 over dense alone**, at
  1.6 ms p50 because there is no embedding and no fusion, just one index lookup.
  The stronger single channel, and on R@8 already a match for Pi's ranker alone.
- **Lexical only, hand-rolled TF-IDF** (`zvec_sparse`, the analyzer this switch
  replaced): R@1 −1.81pp, R@8 −0.06pp — behind zvec's FTS at every k. That is
  what the switch bought on the lexical side alone.
- **Fusing dense with the FTS channel**: R@1 +6.67pp, R@4 +8.30pp, R@8 +7.95pp at
  pool 16 (+8.36 / +9.47 / +9.47 at the shipped pool 64). Neither channel beats
  the baseline on its own at R@1 (−2.3 and −0.5), and together they are +6.7 —
  the fusion is worth more than the better channel is worth alone, which is this
  extension's core empirical claim. Dropping dense costs 7.1pp R@1 against
  `zvec_fts` (203 wins / 81 losses / 1426 ties) and dropping FTS 9.0pp against
  `zvec_dense` (234 / 81 / 1395).
- **Candidate pool** (`zvec_hybrid` → `zvec_hybrid_p64`): R@1 +1.7pp, R@4 +1.2pp,
  R@8 +1.5pp. The only change shipped this round, and it is a recall knob rather
  than a latency one: the pool's cost is smaller than this machine's run-to-run
  noise (§5). Two
  single-channel control rows (`zvec_dense_p256`, `zvec_fts_p256`) return lists
  identical to the last digit, so the effect is the *rank gap between channels*
  being closable, not "better candidates" (§5 has the 16/32/64/128/256 sweep).
- **A third FTS field** (`run_channels.ts`): ngram(4,4) as its own store, five
  weightings (dense 0.30/0.40/0.50 × standard 0.30/0.40 × ngram 0.15/0.20/0.30):
  R@8 90.2–91.4 against 91.2 for the two-channel baseline; the best case is
  +0.23pp [−0.23,+0.76]. A **fourth** (name-only store, three weightings) is
  equally flat (90.9–91.3, best +0.12 [−0.47,+0.70]) — the channels are less
  complementary than the
  dense/FTS pair, and each extra one costs another store plus 1.3–2.8 ms p50.
- **A second dense field over a shorter view** (`run_docview.ts`): embed
  `name + description` only (no parameter names, no namespace) as a third view:
  **R@1 60.8 → 62.6, +1.81 [+0.58,+3.04]**, MRR 0.7159 → 0.7290, R@8 flat (91.6,
  +0.41 [−0.23,+1.05]); adding a fourth view reaches R@4 +1.75 [+0.70,+2.92] and
  R@1 62.8. Measured, **not the form that shipped**: this variant costs the same
  second vector field but leaves R@8 flat, so v3 ships the property-name view
  below, which moves R@1 by the same amount and R@8 by +0.5.
- **The same view, at the shipped pool, and its cheap substitute** (`run_head.ts`):
  the control reproduces 60.8 / 84.0 / 91.0 exactly; two dense views + FTS give
  **R@1 +1.75 [+0.58,+2.87], R@4 +0.94 [+0.06,+1.93]**, and four views
  **R@4 +1.64 [+0.47,+2.81]**. Repeating the description inside the *one* shipped
  document gets half of that (+0.70 R@1, +0.76 R@4) for a re-index and nothing
  else. The opposite is true for the lexical half: FTS over `name+description`
  costs **−2.69 R@1 / −1.29 R@8**, because parameter names are the anchors BM25
  matches on (62 queries lose the gold, 14 gain it). Also negative there: an idf
  name-match boost (0 on the shipped config), a name-only dense store (−1.6 R@1),
  and permuting the fused head by any single view (−4 to −10 R@1). §5.1 has the
  table.
- **Which half of the parameter block carries the signal** (`run_params.ts`): the
  block is 33 tokens at p50 (73 at p90) but only **2.5 distinct property names**
  — the remainder is per-property prose. Truncating it to 40 tokens is flat
  (+0.47 R@1, R@4 −0.12), so *length* is not the problem. Dropping the
  per-property descriptions and keeping the names, on the dense side only, is
  worth **53.3 vs 50.1 R@1 single-channel** and **62.3 / 85.9 fused** (+1.52
  [+0.18,+2.98] / +1.93 [+0.82,+2.98]); doing the same to the lexical side costs
  **−12.9 R@8**, because 53 queries reach the gold only through property
  descriptions. The parity-safe packaging — Pi's document on both channels plus
  a names-only dense view at 0.20/0.40/0.40 — is **62.8 / 85.7 / 91.5**, +2.05
  R@1 [+0.88,+3.27] and +1.70 R@4 [+0.58,+2.81], the only second-view setup here
  whose R@8 does not go negative. This is the one lever from this section that
  shipped (v3, the default): one collection with two vector fields, +0.8 MB on
  disk and no measurable query cost, not the 4.5 MB a second store costs in the
  harness. §5.2 has the table, the measured cost and the production re-check.
- **Re-ranking the fused list** (`run_rerank.ts`): adding lexical coverage of the
  query terms with weight 0.05–0.8 gives R@8 90.9–91.3 and R@1 60.8–61.1 — the
  candidates were already retrieved; a lexical prior cannot reorder what the
  semantic score got wrong. z-score / top-M normalization / FTS hit-bonus are
  the same story (88.4–90.9, all ≤ baseline; negative-results table in §5).
- **Cross-encoder re-ranking** (`run_cross_encoder.ts`): the other second stage,
  and it loses harder. `ms-marco-MiniLM-L-6-v2` over the fused pool gives
  **60.3 R@1 at depth 8 / 58.2 at depth 64** against 62.8 for the order it was
  handed (−2.5pp [−4.8,−0.3] at depth 8), R@4 −2.1, R@8 flat, +134ms/query.
  `bge-reranker-base` is worse (68.0 vs 77.8 R@1 on the first 400 queries,
  −9.8pp) and costs 0.9s. Blending the CE score at 0.25 with the fused rank —
  the only variant that keeps the head intact — holds R@1 at 62.5
  (−0.3pp [−2.2,+1.6]) and buys +0.7 R@4 / +0.7 R@8, which is not worth 134ms.
  Of the 232 times it overruled a head that was right, 54 landed on a tool
  whose name is a lookalike of the gold (the pool merges every question's API
  set, so `Movies_1_FindMovies`, `Movies_3_FindMovies` and `Media_3_FindMovies`
  all sit in it) and 178 on something else. Lookalike names are exactly where
  the fused ranker's exact-token signal is strongest and a passage-level
  cross-encoder has nothing to go on. The 98.9% candidate ceiling is real, but
  an off-the-shelf CE cannot spend it here.

Per question, at each k, the 1,710 questions split like this:

| Hit in top-k | @1 | @4 | @8 |
|---|---|---|---|
| both channels | 612 | 1,112 | 1,300 |
| dense only | 245 | 176 | 151 |
| FTS only | 276 | 194 | 137 |
| neither | 577 | 228 | 122 |
| **either channel (oracle pick)** | **1,133 (66.3%)** | **1,482 (86.7%)** | **1,588 (92.9%)** |
| 0.5/0.5 fusion, pool 16 | 1,010 (59.1%) | 1,416 (82.8%) | 1,530 (89.5%) |
| **0.5/0.5 fusion, pool 64 (shipped)** | **1,039 (60.8%)** | **1,436 (84.0%)** | **1,556 (91.0%)** |

The four bucket rows are pool-independent: each channel's own top-8 is the same
list whatever pool the fusion later draws from (§5's control rows).

The two channels are wrong on genuinely different questions: each is right on
roughly 250 questions where the other is not, at @1. The pool-16 fusion converts
some of that — it picks up 39 answers that neither channel found at rank 1 by
itself — but it also drops 162 questions that one of the two channels did have.
The wider pool recovers 29 of those (1,010 → 1,039). **The oracle row is the
headroom: a better ranker over the same two channels could sit at 66.3% R@1
instead of 60.8%**, so ~5.5pp is pure ordering. §5 walks through every ordering
idea that was tried; none of them collected it, which is why the remaining work
there is described as label ambiguity rather than a fusion bug.

There is one slice where dense counts for least: `live_simple` (a single,
paraphrased question). R@4 there is 51.9% dense only, 59.3% FTS only, 61.6% fused
at pool 16 — 2.7pp above the baseline's 58.9%, rising to 5.4pp at the shipped
pool, but the thinnest of the three scenarios. Everywhere else the fusion clears
the baseline by a wide margin at pool 64: `simple` 94.2% vs 90.2% and
`live_multiple` 84.9% vs 72.3% on R@4. So the honest statement is "dense pays off
overall, and `live_simple` is where it adds least", not "dense is free".

- **Document rendering**: swapping in a richer `render_tool_text` (with parameter
  types and required markers) changes little (R@8 +0.4pp, R@4 −0.9pp), showing the
  gain comes from the ranker, not from "richer text". Conversely, the extension
  need not change Pi's document format to work.
- **Fusion weight**: sweeping 0.25–0.75 on a dev half-set (865 questions), 0.4–0.6
  is a plateau (dev R@8 89.6–90.1); the 0.6 chosen by dev MRR is no better on the
  held-out half (0.6943 vs 0.6989 for 0.5). **Conclusion: the shipped 0.5/0.5 needs
  no tuning.**
- **Fusion rule**: reciprocal rank fusion over the same candidates loses 1.1pp R@1
  and 0.007 MRR while gaining 0.8pp R@8, across every k from 10 to 100 (§5). The
  weighted sum stays the default; RRF is available as a mode rather than the
  default because the top of the list is what `tool_search` shows first.
- **Not zvec's native `weighted` reranker**: `src/fusion.ts` is a different
  function from the one `multiQuerySync` would apply, not a different
  implementation of the same one. zvec normalizes each list analytically (FTS →
  `2·atan(s)/π`, COSINE → `1 − s/2`) and multiplies the weights as given;
  `fuseLists` min-max normalizes each list over its candidate pool and
  renormalizes the weights over the lists that returned hits — the step the
  native path cannot take, and the one every degradation path depends on.
  Measured over identical pools (`run_native_rerank.ts`, 200 BFCL queries, bekko
  rather than the minilm the rows above hold to, and at pools of 10 and 64
  rather than this section's 16):

  | store                  | pool             | top-1 agrees | top-4 set | top-8 set | top-8 order |
  | ---------------------- | ---------------- | ------------ | --------- | --------- | ----------- |
  | three lists 0.2/0.4/0.4 | 10               | 96.0%        | 56.0%     | 11.5%     | 3.0%        |
  | three lists 0.2/0.4/0.4 | **64 (shipped)** | 96.0%        | 73.5%     | 42.0%     | **15.0%**   |
  | two lists 0.5/0.5       | 10               | 93.0%        | 65.5%     | 13.0%     | 3.0%        |
  | two lists 0.5/0.5       | **64 (shipped)** | 93.0%        | 79.5%     | 44.5%     | **15.0%**   |

  The head of the list is largely the same ranking and the tail is not. An
  earlier revision of this report called the two equivalent on 10 probe queries,
  which is what a 96% top-1 agreement looks like at n=10; the same note blamed a
  `mutex lock failed` abort at `process.exit` on `multiQuerySync`, and that abort
  belongs to `onnxruntime-node` 1.21.0 (`CONTRIBUTING.md`). The probe now ends in
  `process.exit(0)` with both handles open and the embedder loaded, which makes it
  the regression guard for that teardown path too. Run on all three platforms this
  package ships on — darwin-arm64/node 22.19.0, linux-x64/node 24.19.0,
  win32-x64/node 24.22.3, all on zvec 0.8.0 — it exits 0 everywhere, and every row
  of the table above comes out identical, so neither the ranking nor the teardown
  is platform-dependent.
- **Tokenizer**: the default `standard` analyzer is not the ceiling. ngram(4–4)
  indexes `send_email` so that `mail` matches, worth +2.4pp R@1 and +0.016 MRR
  at pool 16 (+1.9 and +0.013 once the pool is 64 — the two knobs overlap) —
  but it produces no token at all for Chinese queries shorter
  than four characters (§5, "Tokenizer"). `standard` stays the default because
  the gain is English-only and costs ~+27% p50 and 2.3× the store; the tokenizer
  is exposed as `openOrBuild(..., { fts: { tokenizer, filters, extra } })`.

| dense weight | dev R@4 / R@8 / MRR | held-out R@4 / R@8 / MRR |
|---|---|---|
| 0.25 | 80.6 / 89.0 / 0.6792 | 79.5 / 88.3 / 0.6706 |
| 0.40 | 82.8 / 90.1 / 0.6977 | 81.4 / 89.2 / 0.6903 |
| **0.50 (shipped)** | 83.2 / 89.6 / 0.7014 | 82.4 / 89.3 / **0.6989** |
| 0.60 | 82.7 / 89.8 / **0.7018** | 82.0 / 89.1 / 0.6943 |
| 0.75 | 79.1 / 87.5 / 0.6775 | 80.0 / 88.0 / 0.6690 |

## 9. Resident memory

Every other section prices a query in tokens or milliseconds. This one prices the
session in pages, because the extension loads a native runtime and a native
collection into Pi's own process, and neither shows up in a latency table.

`benchmarks/run_memory.ts` measures the way the extension is actually used: in a
process that has *already loaded Pi*. It is the one section whose numbers are its
own stdout rather than a `results/*.json` file, because a memory profile is a
property of one process and cannot be merged across runs. That baseline is the whole method —
`src/index.ts` imports `getAgentDir` at runtime, so measuring from an empty
`node` charges the extension for ~150 MB of Pi's module graph that a real session
has already paid for. Both origins are printed; every number below is against the
Pi one.

macOS (darwin 24.6.1, arm64), Node v22.19.0, `--expose-gc`, the 1,094-tool BFCL
corpus, two collections before each reading so the heap column says what is live
rather than what has not been swept yet:

| stage | `bekko` (default) | `potion` |
|---|---|---|
| `node` + `tsx` loader | 87 MB | 81 MB |
| Pi host loaded — **the baseline** | 236 MB | 234 MB |
| extension module graph | +13 MB | +12 MB |
| model loaded, one text embedded (256-d) | **+245 MB** | **+110 MB** |
| …then 1,094 more texts embedded | +0.4 MB | +0.0 MB |
| first `tool_search` — model + collection built | +327 MB | +190 MB |
| …of which the collection (13 MB on disk, §5.5) | ~+90 MB | ~+80 MB |
| steady, after 1,200 distinct queries | **+342 MB** | **+200 MB** |
| …of which V8 `heapUsed` | +37 MB | +17 MB |
| …of which `external + arrayBuffers` | **+0.1 MB** | +130 MB |

### `external` is the trap

`potion` reads its 34 MB safetensors table into a JS `ArrayBuffer`, so it reports
honestly: +130 MB of `external + arrayBuffers` against +110 MB of RSS. `bekko`
hands the same job to ONNX Runtime, a `dlopen`'d C++ library that allocates from
its own arena and never tells V8 — **+245 MB of RSS against +0.1 MB of
`external`**. A footprint claim built on `memoryUsage()` alone therefore
understates the shipped default by three orders of magnitude while looking
*accurate* for the fallback, which is the worst combination: the one model that
measures clean is not the one that ships. RSS covers both, so RSS is the only
number reported here. It is also the only one that is platform-specific — these
are macOS-arm64 binaries, and another platform's ONNX and zvec size differently.

Embedding is flat rather than per-text: the 1,094 texts after the first cost
+0.4 MB, so a model's price is its runtime and its weights, not the work done
with them. The collection is the other native block — a 13 MB store holding
1,094 × 2 × 256-d vectors plus the FTS index, resident at ~90 MB.

### Long sessions, and the corpus memo

The build stage carries ±20 MB of run-to-run spread, so what a long session costs
is best read as the growth *from the first search to the steady one*. That growth
was not flat until the corpus was memoized (`src/corpus.ts`). Pi's
`getAllTools()` is `Array.from(this._toolDefinitions.values()).map(…)`: a fresh
array of fresh objects per call, with nothing an extension can hold a reference
to. Every `tool_search` therefore re-concatenated all 1,094 tools' names,
descriptions, schema text and namespaces into two document strings each — about
4 MB of short-lived strings per query — and re-hashed them all again for the
store signature. V8 grew the heap to suit and did not give the pages back.

| queries after the first | corpus rebuilt per call | corpus memoized |
|---|---|---|
| 300 | +61 MB | +25 MB |
| 1,200 | +69 MB | **+3 MB** |
| peak RSS over the Pi baseline (1,200) | +448 MB | +364 MB |
| steady RSS over the Pi baseline (1,200) | +426 MB | +342 MB |

The memoized column is inside the build's own ±20 MB noise, so it reads as flat;
the rebuilt column grows with the query count. Neither is a leak — calling
`index.search()` 325× in a loop, with no extension above it, moves RSS +1.5 MB,
so the collection does not accumulate per query. What grew was the caller's
garbage.

The harness also loads every tool it finds, so by the end `overFetch` is
`max(16, 8 + 1095, 64)` and each query asks the index for the whole corpus back.
That is a recall knob behaving as designed (§5, "The candidate pool was the
ceiling") and its allocations are collected — but it is why the memoized column
is +3 MB rather than +0.

One measurement this cannot make: an ONNX session and a tokenizer cannot be
unloaded, so a second configuration in one process would report the first one's
floor as its own. Every row above is its own `node` invocation, and `--model-only`
splits the model from the collection without building a store.

## Real bugs found and fixed during benchmarking

The first benchmark run **silently degraded to BM25** on 1,094 tools:

```
[pi-tools-search] index build failed, falling back to BM25:
Too many docs: 1094 exceeds max write batch size of 1024
```

zvec caps one write at 1,024 documents, but `openOrBuild` inserted the whole
corpus in one `insertSync`; the failure was caught into the BM25 fallback, making
"extension installed" exactly equivalent to "no extension" — with only a log line
to show for it. Fixed by inserting in batches of 512 (`zvec-index.ts`); all hybrid
numbers here run on the fixed version.

A naming conflict also surfaced: BFCL genuinely contains a function named
`tool_search`, and registering it alongside the extension's `tool_search` makes Pi
refuse to load the whole extension (`Tool "tool_search" conflicts with ...`). In
production, if some MCP server exposes a same-named tool, the extension fails
entirely rather than just for that tool. That is a Pi naming constraint, not
something this extension can solve, but worth knowing.

The third defect was in this repository's harness rather than in the extension,
and it moved every number in §5: `export_dataset.py` read the query as
`question[0][0]["content"]`. Some BFCL entries open the first turn with a system
message (`[system, user]`), so 48 of 1,710 queries (37 `live_multiple`, 11
`live_simple`) were scored against the system prompt ("You are a helpful
assistant…") instead of the user's request — unmatchable by construction, since
no tool description shares a term with it. Fixed by taking the last `user`
message of the turn: on those 48 queries the shipped configuration gained 11 hits
(22 → 33), R@8 moved 90.35% → 91.0%, and every table here was regenerated from
the fixed export. `corpus.json` did not change, so the index cache still applies.
The baseline was re-run on the same fixed queries; `benchmarks/results/*.json`
and this report are from that run.

## Limitations

1. **English only.** BFCL questions are all English, so this report does **not**
   quantify "works in Chinese". The structural part is narrower than it used to
   be: Pi 1.5.0's `tool_search` splits on `[^\p{L}\p{M}\p{N}]+` and falls back to
   `Intl.Segmenter` for non-ASCII runs, and its changelog records the fix for
   Chinese, Japanese and Thai, so a Chinese query does yield Chinese terms rather
   than an empty set. What it still cannot bridge is vocabulary: a Chinese
   question against an English description shares no term, and BM25 scores zero.
   This extension's FTS channel tokenizes non-Latin text — the bilingual fixture
   test asserts that `给钉钉群发送一条消息` returns the Chinese-described tool at
   rank 1 — and its dense channel is multilingual, so it matches across languages
   instead of waiting for a shared word.
2. **Top-1 is still wrong 40% of the time.** R@1 is 61.5% with the default Bekko
   table (60.8% on the MiniLM row §5 measures) against 52.4% for the installed
   Pi 1.5.0. If your flow hinges on the single best tool, that is an improvement
   but not a solution.
3. **Token savings depend on "how many tools you would otherwise declare".** 40
   tools is 87.6%/turn, 200 tools is 97.5%/turn; the saving is only dramatic when
   there are too many tools to declare in full. The whole-session figure (−64.5%)
   is smaller than the single-turn declaration figure because of the extra round
   trip.
4. **The lexical channel is BM25, not a learned sparse model.** zvec's FTS index
   scores term matches with stemming; it is not SPLADE. The `zvec_sparse` row is
   the hand-rolled TF-IDF vector that row *replaced*, kept as an ablation — it is
   not the shipped path. Its tokenizer keeps `snake_case` identifiers as one
   token (measured: a query for `alpha` does not match a document containing
   `alpha_beta`), so a tool name's component words are reachable only through the
   description — unless an ngram tokenizer is used. That is now measured, not
   assumed: ngram(4–4) closes the gap (+2.4pp R@1 at pool 16, +1.9pp at the
   shipped pool) but loses Chinese queries shorter than four characters, so
   `standard` remains the default and the tokenizer is an option (§5). Keeping
   both — two FTS fields, one per tokenizer, fused with dense — was measured and
   buys nothing (`run_channels.ts`: 90.2–91.4 R@8 against 91.2 for two channels,
   every CI crossing zero), so it is not implemented; a fourth name-only channel
   is equally flat.
5. **Fusion is a min-max weighted sum** (0.5/0.5 on the single-view stores these
   ablations ran on), not RRF, and not zvec's native `weighted` reranker either —
   that is a different function, and §8 measures the drift between the two instead
   of claiming an equivalence. RRF was measured, not assumed: it is 1.1pp lower on
   R@1 and 0.8pp higher on R@8 (§5), so it is shipped as a mode (`fusion: "rrf"`)
   rather than as the default.
6. **k is 8** (Pi's `DEFAULT_TOOL_SEARCH_LIMIT`), not 4. A smaller k would save
   more tokens per turn (fewer schemas re-sent on turn 2), but was not tuned here.
7. **The extension over-fetches, and that favors it.** It now takes 64 candidates
   per channel, then filters already-active tools down to 8; the baseline takes 8
   directly. With an empty active set this is equivalent to "a larger candidate
   pool" — an advantage counted into §5, and the single change that produced the
   91.0% row. Its latency cost is real but unmeasurable at this scale: +0.9 ms
   p50 in the quietest back-to-back pair (9.0 → 9.9 ms), and inside run-to-run
   noise otherwise. Calling it a free win would be wrong; calling it a latency
   regression would be worse.
8. **End-to-end rests on one model and stub tools.** §7's scale run is 1,710
   questions, but a single model (qwen3.8-max), single-turn sessions, and stub
   tools that return `ok`. It measures which tool the model reaches for, not
   whether the resulting call would have worked; and a second model could route
   differently even with identical `tool_search` output.
9. **The token extrapolation to 1,094 is a linear fit** (169.2 tokens/tool, four
   measured points, R²=0.9996, max residual 794 tokens), not a measurement — a
   single 1,094-tool request exceeds the context window and cannot be measured
   directly.
10. **A dataset defect.** For `live_multiple_1052-79-0` the gold answer
    `find_closest` does not match the schema name `restaurant_search.find_closest`
    (the BFCL answer dropped the namespace). This report resolves intent by
    "unique suffix match"; the 1 query that still cannot be resolved is dropped
    and counted.
11. **Index build is 1.1 s with the default table, ~90 s with MiniLM** (1,094
    tools, two dense views; ~80 s with `PI_TOOLS_SEARCH_NAME_VIEW=0`). A one-time first-use
    cost, served
    from cache afterwards. A corpus change (MCP servers added/removed) triggers a
    rebuild. The schema carries an index version (`INDEX_VERSION` in
    `src/signature.ts`), so upgrading across an on-disk format change rebuilds
    instead of silently querying a field the old store does not have.
12. **The BM25 fallback is level with the baseline, not better.** `bm25_cjk`
    scores R@1 +1.2pp and R@8 −0.1pp against `bm25_pi` on English — level within
    noise, and 1.6pp behind on `live_multiple` R@8. It has no stemming and treats
    `_` as part of a token where Pi splits on it, so it exists only to keep the
    extension working when zvec is unavailable; it is not a fallback that
    improves anything.
13. **Each question here needs only one tool, so the saving does not extrapolate
    blindly.** Loaded tools stay active; a task that uses dozens of tools will see
    deferred converge toward direct plus extra retrieval turns. The token saving
    assumes "each task needs only a small subset of tools".
14. **The baseline moves with Pi.** §5 imports whatever Pi is installed — 1.5.0
    here, both its ranker and its document builder — so the deltas track the
    package users actually run, at the cost of not being pinned: a Pi upgrade
    moves these numbers without this extension changing at all.
15. **R@8 ≈ 91% is close to this corpus's ceiling, which is a property of the
    corpus.** At the shipped pool the right tool is inside the union of the two
    candidate lists 98.9% of the time but inside the top 8 only 91.0%. Of the 154
    remaining misses, 25 never enter either candidate list (paraphrase with no
    shared term), 41 are ordering losses on a candidate one channel did find, and
    88 rank low in both. The corpus keeps several tools per capability
    (`calculate_probability` vs `card_game_probability.calculate`,
    `get_event_date` vs `european_history.get_event_date`) and 61 leaf names are
    shared by 164 tools; the 210 queries whose gold has two or more near-identical
    descriptions score 58.6% R@4 / 74.3% R@8 against 87.7% / 93.5% for the rest
    (§5). An agent handed the sibling is not blocked, so R@8
    understates usefulness — but the ceiling is corpus-specific and this report
    cannot say where a differently labelled corpus saturates.

## Conclusion: when it is worth installing

**Worth installing:**
- Many tools in total (hundreds to thousands — e.g. several MCP servers + a full
  business API), where declaring everything is unaffordable (200 tools ≈ 34k
  tokens/turn, 1,094 tools ≈ 186k/turn);
- The model needs to **see 4–8 candidates at once** before choosing
  (`tool_search`'s default semantics);
- Chinese / multilingual queries must match English tool descriptions;
- You use a deferred/codemode loading strategy — where 87% (40 tools) to 97%
  (200 tools) of per-turn tokens are a net saving.

**Not worth installing:**
- **Fewer than ~100 tools, all English:** the built-in BM25 answers in under
  2 ms versus 10–13 ms, and the retrieval advantage here is measured on 1,094
  tools, not on small corpora (the token saving still applies, but that is
  deferred loading's credit, not this extension's);
- You need top-1 to be right essentially always (it is right 61.5% of the time
  with the default table, MRR 0.7180);
- A first-use index build on the order of 90 s (`EMBED_MODEL=minilm`; the default
  Bekko table builds in ~1 s and caches) is unacceptable.

## Reproduce

Everything below runs from the repo root and writes into `benchmarks/results/`
and `benchmarks/.zvec-index/`, both git-ignored: a clean clone starts with no
numbers and no index, and each step rebuilds whatever it needs.

Before the first number:

- **Node ≥ 22.19 and `npm i`.** `package.json` declares
  `engines.node >=22.19.0` and Pi 1.5.0 declares the same floor; `npm i` in the
  repo root installs `tsx`, `prettier`/`eslint`, and Pi itself as a dev
  dependency. The baseline rows import that copy's `Bm25Ranker` and
  `createToolSearchDocument` (`pi-baseline.ts`), so no separate install is needed
  for the retrieval steps, and `npm test` should pass before any number is read.
- **`EMBED_MODEL=minilm` for the retrieval tables.** Every §5 row holds the
  embedder at the 384-d MiniLM so the ranker is the only variable, while the
  *shipped* default has since become the bekko static table
  (`DEFAULT_MODEL_ID` in `src/model.ts`). A bare run of step 2 therefore
  reproduces the current default — the `bekko` row of §5.5 — not the headline
  numbers; prefix the steps you are checking with `EMBED_MODEL=minilm`.
- **A `pi` on `PATH` and a configured chat model** for the steps that drive a
  live agent (§1.2, §4/§4b token counts, §7): they measure an agent, not a
  ranker. `run_e2e.py` honours `PI_BIN`/`PI_MODEL`, but `run_token_scaling.py`
  and `probe_tool_search_cost.py` call plain `pi`, so `PATH` has to resolve to
  the version under test.
- **Python 3, standard library only.** No venv, no `datasets`, no `pyarrow`.
  Only step 1 touches the network; every other step reads the checked-in
  `corpus.json` / `queries.json` or the stores it builds locally.
- **`BAILIAN_API_KEY` only for the `embed: "bailian"` rows** (§5.3, §5.4, §5g–5h):
  17 of the 59 configs. Every other row is local and keyless.
- **Disk and downloads.** Model weights land in `PI_TOOLS_SEARCH_MODEL_CACHE`
  (`~/.cache/pi-tools-search` by default, 34 MB–629 MB per model), and each
  distinct document view, tokenizer or model gets its own store under
  `benchmarks/.zvec-index/` — that is where the ~25 min and the disk go.

Knobs shared by every `run_retrieval.ts` invocation:

| Variable | Effect |
|---|---|
| `CONFIGS` | Comma-separated config ids. **Omitted runs all 59.** Keep `bm25_pi` in any subset — it is the baseline every other row is paired against |
| `BENCH_OUT` | Output file inside `benchmarks/results/` (default `retrieval_results.json`) |
| `BENCH_LIMIT` | Rank only the first N queries. A smoke knob, not a shortcut: the first questions in file order are easy ones |
| `BENCH_SWEEPS=0` | Skip the bootstrap/sweep sections; the summary table survives |
| `REBUILD=1` | Delete and rebuild the stores this run touches |
| `BENCH_DATA_DIR` / `BENCH_STORE_DIR` | Point the corpus or the index somewhere else |
| `BENCH_FINAL_K` | Keep more of each ranked list (default 8 = what one `tool_search` call loads); recall@1/4/8 stay fixed cutoffs |
| `EMBED_MODEL` | Which local model a row that names none embeds with (default `bekko`); `minilm` is what the §5 tables were taken with |
| `BAILIAN_API_KEY`, `BAILIAN_EMBED_DIM`, `BAILIAN_EMBED_MODEL` | Credential, width and model name for the remote rows |
| `PI_TOOL_JS` / `PI_DIST` | Import a different installed Pi as the baseline; the file used is recorded as `meta.pi_tool_js` |

```bash
# 1) Export the BFCL corpus and queries (one-time; writes corpus.json / queries.json).
#    Both files are committed and the export is deterministic, so this is a
#    re-derivation check (same md5) rather than a prerequisite for steps 2+.
python3 benchmarks/export_dataset.py

# 2) Retrieval evaluation: the full CONFIGS matrix (59 rows) + paired bootstrap
#    + sweeps. The tokenizer variants (§5) each build their own store, keyed by
#    tokenizer; the baseline is the Pi installed here, and the run aborts if none
#    resolves. 17 of the 59 rows call Bailian, so the bare command needs
#    BAILIAN_API_KEY — without it the first such row takes the whole run down:
#      index build failed (embed), falling back to BM25: BAILIAN_API_KEY is not
#        set; the bailian embedder needs it
#      Error: zvec index unavailable for pi-v3-text-qwen; refusing to report a
#        BM25 fallback as hybrid
#    Start with these instead; §5i is the keyless multi-model matrix.
BENCH_LIMIT=50 CONFIGS=bm25_pi BENCH_SWEEPS=0 BENCH_OUT=smoke.json \
  npx tsx benchmarks/run_retrieval.ts    # ~1 s: no store, no download, no key
CONFIGS=bm25_pi,zvec_hybrid_two_views BENCH_SWEEPS=0 \
  npx tsx benchmarks/run_retrieval.ts    # the shipped pair; downloads the 384-d
#                                          model, builds one store (~90 s)
BAILIAN_API_KEY=… npx tsx benchmarks/run_retrieval.ts   # the full matrix
#    → benchmarks/results/retrieval_results.json (REBUILD=1 rebuilds the index)

# 3) Latency vs scale (10 → 1094 tools)
npx tsx benchmarks/run_latency_scaling.ts
#    → benchmarks/results/latency_scaling.json

# 4) Token cost vs scale (0 → 400 tools measured, extrapolated to 1094)
python3 benchmarks/run_token_scaling.py
#    → benchmarks/results/token_scaling.json

# 4b) Per-field breakdown of the 855 tokens
python3 benchmarks/probe_tool_search_cost.py

# 5) Where the remaining ~9pp goes (all negative except the pool): candidate
#    ceiling and lexical-coverage rerank / multi-channel fusion / short documents
npx tsx benchmarks/run_rerank.ts
#    → benchmarks/results/rerank_results.json
npx tsx benchmarks/run_channels.ts
#    → benchmarks/results/channels_results.json (3 extra zvec stores)
npx tsx benchmarks/run_docview.ts
#    → benchmarks/results/docview_results.json (2 stores: full / short view)

# 5b) Cross-encoder over the fused list: depth and blend sweeps, one scoring
#     pass per query, plus the twin problem that makes it lose (§5)
npx tsx benchmarks/run_cross_encoder.ts   # BENCH_LIMIT=100 for a smoke run
#    → benchmarks/results/rerank_cx_results.json
#    Defaults to Xenova/bge-reranker-base (the multilingual table); the row
#    quoted first in §5 is ms-marco:
RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2 BENCH_OUT=rerank_cx_msmarco.json \
  npx tsx benchmarks/run_cross_encoder.ts
#    RERANK_POOL / RERANK_DEPTHS / RERANK_ALPHAS / RERANK_BLEND_DEPTH override
#    the pool and the two sweeps.

# 5c) Every query that misses @8, with each channel's rank for the gold, the score
#     gap to the cut, the cause partition, and the same query against the installed Pi
npx tsx benchmarks/run_badcases.ts
#    → benchmarks/results/badcases.json

# 5d) Can the head (R@1/R@4) be moved? Second document view, description-twice,
#     name boost, name-only store, head re-rank — all at the shipped pool of 64
npx tsx benchmarks/run_head.ts
#    → benchmarks/results/head_results.json (4 stores: full / short / name / desc2)

# 5e) Which half of the parameter block carries the signal? Property names only vs
#     the first 40 parameter tokens, per channel, plus the 0.20/0.40/0.40 packet
npx tsx benchmarks/run_params.ts
#    → benchmarks/results/params_results.json (4 stores: full / names / capped / two-views)

# 5f) The shipped comparison: Pi BM25 vs one dense view vs two dense views (v3)
CONFIGS=bm25_pi,zvec_hybrid_p64,zvec_hybrid_two_views BENCH_OUT=pi_compare.json \
  npx tsx benchmarks/run_retrieval.ts
#    → benchmarks/results/pi_compare.json

# 5g) A stronger embedder over the network (§5.3)
BAILIAN_API_KEY=… CONFIGS=bm25_pi,zvec_hybrid_two_views,zvec_hybrid_two_views_qwen,\
zvec_qwen_instruct,zvec_qwen_instruct_d50,zvec_qwen_instruct_d60,zvec_qwen_instruct_d70,\
zvec_qwen_instruct_d85,zvec_qwen_instruct_dense_only,zvec_qwen_instruct_names_only \
  BENCH_OUT=qwen_embedder.json npx tsx benchmarks/run_retrieval.ts
#    → benchmarks/results/qwen_embedder.json
#    2048-d, for the width comparison:
BAILIAN_EMBED_DIM=2048 BAILIAN_API_KEY=… \
  CONFIGS=zvec_qwen2048_instruct,zvec_qwen2048_instruct_d50 \
  BENCH_OUT=qwen_2048.json npx tsx benchmarks/run_retrieval.ts
#    → benchmarks/results/qwen_2048.json
#    (both need BAILIAN_API_KEY; every query goes over the network)

# 5h) The shipped remote configuration: instruction on the dense side only (§5.4)
BAILIAN_API_KEY=… CONFIGS=bm25_pi,zvec_hybrid_two_views,zvec_qwen_instruct_d70,\
zvec_qwen_denseprefix_d70,zvec_qwen_denseprefix \
BENCH_OUT=qwen_prefix.json npx tsx benchmarks/run_retrieval.ts
#    → benchmarks/results/qwen_prefix.json
#    zvec_qwen_denseprefix_d70 is what the extension runs: dense-side instruction,
#    0.70/0.15/0.15. zvec_qwen_denseprefix keeps the dense-side instruction and the
#    local weights (the decoupled row above).

# 5i) Five local models × two weight splits (§5.5) — no key, no network
CONFIGS=bm25_pi,zvec_hybrid_two_views,zvec_hybrid_two_views_d70,\
zvec_potion_two_views,zvec_potion_two_views_d70,zvec_gemma_two_views,\
zvec_gemma_two_views_d70,zvec_qwen3_two_views,zvec_qwen3_two_views_d70 \
BENCH_OUT=models_results.json npx tsx benchmarks/run_retrieval.ts
#    → benchmarks/results/models_results.json
#    Bekko writes its own file: it is the one arm that pulls an INT8 graph, and
#    running it alone keeps that download out of the matrix above.
CONFIGS=bm25_pi,zvec_bekko_two_views,zvec_bekko_two_views_d70 BENCH_SWEEPS=0 \
  BENCH_OUT=bekko_results.json npx tsx benchmarks/run_retrieval.ts
#    → benchmarks/results/bekko_results.json
#    Each model downloads once into PI_TOOLS_SEARCH_MODEL_CACHE (487 MB / 34 MB / 57 MB /
#    336 MB / 629 MB) and builds its own store. The whole matrix took ~25 min on
#    a cold cache, most of it the two large models.

# 5j) The client-side fusion against zvec's native `weighted` reranker over
#     identical candidate pools (§8) — no key, no network. Doubles as the
#     teardown probe: the run ends in process.exit(0) with both handles open,
#     so the abort src/index.ts documents would surface as a non-zero exit.
npx tsx benchmarks/run_native_rerank.ts
#    → benchmarks/results/native_rerank_results.json (4 stores: two views ×
#      client + shadow; BENCH_LIMIT / POOLS / VIEWS narrow it to a smoke run)

# 6) End-to-end (real Pi sessions; needs a configured chat model). A small slice
#    of the same instrument: 200 tools x 60 questions, BM25 against the default
#    Bekko ranker. Add zvecpotion/zveclocalqwen/zvecqwen to --modes for the other
#    three arms; `direct` (all tools declared up front) is the cost ceiling of §1.
python3 benchmarks/run_e2e.py --tools 200 --queries 60 --modes bm25,zvec
#    → benchmarks/results/e2e_results.json

# 6b) The five-arm run in §7: 1,093 tools × 1,710 questions, one file.
#     PI_BIN pins the binary — an e2e run takes its BM25 baseline from whatever
#     `pi` it launches, so all arms must share one version. 1.5.0 is the
#     baseline; anything older is a different ranker and a different table.
#     PI_MODEL pins the chat model for the same reason: the rows already in the
#     file carry the model that answered them, so a resumed arm has to be driven
#     by the same one or the delta mixes two models.
npm i -g @earendil-works/pi-coding-agent@1.5.0    # or point PI_BIN at any 1.5.0 build
BAILIAN_API_KEY=… PI_BIN=$(command -v pi) PI_MODEL=qwen3.8-max \
    python3 benchmarks/run_e2e.py \
    --tools all --queries all --categories all --jobs 12 --timeout 600 \
    --modes bm25,zvec,zvecpotion,zveclocalqwen,zvecqwen \
    --out benchmarks/results/e2e_results_bfcl_v3.json
#    → benchmarks/results/e2e_results_bfcl_v3.json; --resume continues, --redo
#      <mode> re-runs one arm, --only <query ids> repairs single rows in place.
#      Each zvec arm needs its own store: --prepare-only builds one in a separate
#      pass (the local Qwen3 build is ~7 min for 1,093 tools; potion's 34 MB table
#      builds in ~1 s). `zvecpotion` is the arm with no native runtime: it reads a
#      `safetensors` table in plain JS, so it needs neither `onnxruntime-node` nor
#      a key. `zvecqwen` is the only arm that needs BAILIAN_API_KEY; drop it from
#      --modes for a local-only table, and drop `zveclocalqwen` too to run on the
#      default Bekko table with no other download.

# 7) Resident memory (§9). One process per configuration — an ONNX session and a
#    tokenizer cannot be unloaded, so a second model in the same process would
#    report the first one's floor as its own. --model-only prices the weights and
#    the runtime without building a store; --queries sizes the long-session
#    growth; pointing --store at a directory a previous run kept measures the
#    warm reopen instead of the build.
node --expose-gc --import tsx benchmarks/run_memory.ts
node --expose-gc --import tsx benchmarks/run_memory.ts --model potion --queries 1200
node --expose-gc --import tsx benchmarks/run_memory.ts --model-only
#    -> stdout only: a stage table, both origins (Pi host / bare node), and the
#       peak RSS sampled while searching. Nothing lands in benchmarks/results/.
```

Environment: macOS (darwin 24.6.1, arm64), Node v22.19.0,
`Xenova/paraphrase-multilingual-MiniLM-L12-v2` (fp32, CPU), zvec 0.8.0, Pi 1.5.0
installed — that installation is the baseline for every delta in this report:
`run_retrieval.ts`, `run_channels.ts`, `run_badcases.ts` and
`run_latency_scaling.ts` all import its `Bm25Ranker` and its
`createToolSearchDocument` rather than carrying a copy. `PI_TOOL_JS`/`PI_DIST`
still override which build is imported, and the one used is recorded as
`meta.pi_tool_js`. The e2e harness cannot import — it launches real sessions — so
it takes the binary from `PI_BIN` and records `meta.pi_version`; the §7 scale run
pinned 1.5.0 for every arm. A single frontier chat model serves the end-to-end
runs. §5.5 runs four opt-in models on the same machine: `minishlab/potion-code-16M-v2`
(float16 static table, no ONNX graph — `src/model2vec.ts`),
`hotchpotch/bekko-static-embedding-v1` (an INT8 table with the mean-pooling baked
into the graph, run through `onnxruntime-node` in `src/static-onnx.ts`, 256 of its
1024 dims), and the q8 ONNX builds of `onnx-community/embeddinggemma-300m-ONNX`
and `onnx-community/Qwen3-Embedding-0.6B-ONNX`, all on CPU. Node v22.19.0 is the
version `.nvmrc` pins (`nvm use` picks it up) and the lowest one the
`node >=22.19.0` floor in both `package.json` and Pi 1.5.0 accepts: anything
older prints `EBADENGINE` on `npm i` and runs the `pi` steps on an unsupported
runtime. The whole 22.x line shares ABI 127, so a `node_modules` installed by an
earlier 22.x still loads unchanged. The §7 pass predates this pin; re-running the
same harness and stores on 22.19.0 moved the five arms by at most 1.1pp, so the
table quotes that one pass rather than mixing two draws of the same distribution
(§7.1 explains why the difference is the chat model re-sampling its queries, not
the runtime).

| File | Role |
|---|---|
| `export_dataset.py` | BFCL v3 → `corpus.json` / `queries.json` |
| `run_retrieval.ts` | Retrieval evaluation (document diff against the installed Pi + the registered configs, incl. the tokenizer and model variants + statistics) |
| `run_latency_scaling.ts` | Selection latency vs tool count, one and two dense views in one process (§6) |
| `run_token_scaling.py` | Per-turn declaration cost vs tool count (real Pi usage) |
| `probe_tool_search_cost.py` | Breaks the 855 tokens into fields (§1.4) |
| `run_rerank.ts` | Candidate ceiling (98.9%) and whether reranking can spend it (§5) |
| `run_cross_encoder.ts` | Cross-encoder over the fused pool: depth and blend sweeps, plus the twin problem that makes it lose (§5) |
| `run_channels.ts` | dense / standard / ngram / name channels fused 3–4 ways (§5, §8) |
| `run_docview.ts` | Second dense field over a shorter document view (§5, §8) |
| `run_badcases.ts` | Every @8 miss at the shipped config: bucket, per-channel rank, score gap, cause partition, and the baseline's answer to the same query (§5) |
| `run_head.ts` | Head-only levers at the shipped pool: second document view, description-twice, FTS without parameters, idf name boost, name-only store, head re-rank (§5.1) |
| `run_params.ts` | Which half of the parameter block carries the signal: property names only vs truncated parameter text, per channel, the parity-safe 0.20/0.40/0.40 packet, and the same packet re-measured through the shipped `openOrBuild` + `search()` path (§5.2) |
| `run_memory.ts` | Resident memory: the stage table behind §9, one process per model, against a Pi-loaded baseline |
| `run_e2e.py` | End-to-end tokens/accuracy (three loading modes, real Pi sessions; `PI_BIN` pins the binary, `--only`/`--redo` repair rows in place; the five `--modes` arms differ only in the ranker — Pi's BM25, default Bekko, dependency-free potion-code 16M, local Qwen3 0.6B, remote `bailian` — so they are one-variable comparisons) |
| `pi-baseline.ts` | Locates the installed Pi's `tool_search` module for the baseline |
| `cross-encoder.ts` / `bailian-embedder.ts` | The second-stage CE wrapper (cache-dir aware, q8 by default) and the HTTP embedder behind the `embed: "bailian"` rows |
| `bench_extension.ts` | Tool fixture for the end-to-end runs (direct / deferred registration) |
| `results/*.json` | The source of every number in this report |
