/**
 * Retrieval benchmark: the pi-tools-search Pi extension vs Pi's built-in
 * BM25 `tool_search`, measured on this repository's own BFCL v3 tool corpus.
 *
 * The question this answers is narrow on purpose: *given the same candidate
 * tools and the same document text*, does the ranker behind `tool_search`
 * put the right tool in front of the model more often, and how fast?
 *
 * Fairness contract:
 *   - Corpus and queries come from `export_dataset.py` (BFCL v3, de-duplicated
 *     by function name, names sanitized to `[^a-zA-Z0-9_-]`).
 *   - The baseline is *the installed Pi*, imported, never re-typed: its
 *     `Bm25Ranker` **and** its `createToolSearchDocument`. The run aborts when
 *     no Pi installation resolves, because a baseline measured against
 *     anything else is not a baseline for what users install.
 *   - The zvec channels rank this repository's `buildDocument`, which keeps the
 *     tool name inside the text: zvec's FTS indexes one text field, while Pi's
 *     ranker reads the name from a separate 3x-weighted field. `meta.
 *     document_diff` records that the two texts differ by exactly that prefix.
 *   - Same `limit` (8, Pi's default) and the same first stage pool for every
 *     zvec configuration.
 *
 * Run: npx tsx benchmarks/run_retrieval.ts
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { buildDocument, buildNameDocument, type ToolDocumentSource } from "../src/document.ts";
import { SparseSpace, type SparseVector } from "../src/sparse.ts";
import { bm25Rank } from "../src/bm25.ts";
import { normalizeScores } from "../src/fusion.ts";
import { ZvecToolIndex, type FtsOptions } from "../src/zvec-index.ts";
import { currentModelId } from "../src/model.ts";
import { localBackend } from "../src/backend.ts";
import { BAILIAN_MODEL, bailianEmbed, bailianStats } from "./bailian-embedder.ts";
import { requirePiToolSearch } from "./pi-baseline.ts";

const HERE = join(fileURLToPath(import.meta.url), "..");
/**
 * `BENCH_DATA_DIR` points the same harness at another export (ToolBench, ...),
 * which keeps its `corpus.json` / `queries.json` outside this directory. The
 * default is the BFCL export committed next to this file.
 */
const DATA_DIR = process.env.BENCH_DATA_DIR ? resolve(process.env.BENCH_DATA_DIR) : HERE;
const CORPUS_PATH = join(DATA_DIR, "corpus.json");
const QUERIES_PATH = join(DATA_DIR, "queries.json");
/** Index stores are per-corpus: a 16k-API store must not overwrite the BFCL one. */
const STORE_DIR = process.env.BENCH_STORE_DIR
  ? resolve(process.env.BENCH_STORE_DIR)
  : join(HERE, ".zvec-index");
const OUT_DIR = join(HERE, "results");

/** Pi's `DEFAULT_TOOL_SEARCH_LIMIT`: how many tools one call loads. */
const FINAL_K_DEFAULT = 8;
/**
 * `BENCH_FINAL_K` keeps more of each ranked list, for the depth probe in §5.6:
 * at 44k the question is not only "is the gold in the top 8" but "how far below
 * the cut does it sit, and would a bigger `limit` reach it". Recall@1/4/8 stay
 * fixed cutoffs so rows remain comparable with every other table here.
 */
const FINAL_K = Number(process.env.BENCH_FINAL_K ?? FINAL_K_DEFAULT);
/** MRR stays capped at 8 even when the lists are longer, so its label stays true. */
const MRR_DEPTH = Math.min(FINAL_K, 8);
/**
 * The pre-§5 shipped pool: the extension used to over-fetch `max(limit * 2,
 * limit + active)` and hand that to the fusion step. It is kept as the default
 * here so every row without an explicit `pool` stays comparable with the older
 * numbers in REPORT.md; the pool that ships today is 64 (`CANDIDATE_POOL` in
 * `src/index.ts`) and appears as `zvec_hybrid_p64`.
 */
const OVERFETCH = FINAL_K_DEFAULT * 2;

/**
 * The baseline module. Defaults to whatever Pi this repository resolves — the
 * version a user gets after `npm i` — and aborts when there is none. `PI_TOOL_JS`
 * or `PI_DIST` still point it at a different build, which is how a release
 * candidate gets checked against an unreleased Pi.
 */
const PI_TOOL_JS = requirePiToolSearch();
/** Writing anywhere but the headline file is an explicit opt-in. */
const OUT_PATH = join(OUT_DIR, process.env.BENCH_OUT ?? "retrieval_results.json");

interface CorpusTool extends ToolDocumentSource {
  id: string;
  name: string;
  description: string;
  parameters?: unknown;
}

interface PiDocument {
  name: string;
  text: string;
}

interface QueryItem {
  id: string;
  category: string;
  query: string;
  expected: string[];
  /**
   * The tools this question was actually asked with. ToolDiscoveryBench ships a
   * per-question catalog (the servers that were connected), so a hit outside it
   * is a hit the harness could never have offered.
   */
  catalog?: string[];
}

interface ToolDocument {
  id: string;
  text: string;
}

// --------------------------------------------------------------------------
// The installed Pi's ranker, as a shape only.
//
// Nothing here re-implements it: `requirePiToolSearch` resolves the installed
// package or throws, so a local copy could only drift from what users run.
// --------------------------------------------------------------------------

interface PiRanker {
  rank(
    query: string,
    documents: readonly PiDocument[],
    limit: number,
  ): Array<{ name: string; score: number }>;
}

// --------------------------------------------------------------------------
// The repository's own document rendering, ported from `_embeddings.py::render_tool_text`.
// --------------------------------------------------------------------------

function renderParameters(schema: unknown): string {
  if (typeof schema !== "object" || schema === null) return "";
  const record = schema as Record<string, unknown>;
  const properties = record.properties;
  if (typeof properties !== "object" || properties === null) return "";
  const requiredNames = new Set(Array.isArray(record.required) ? record.required.map(String) : []);
  const rendered: string[] = [];
  for (const [name, spec] of Object.entries(properties as Record<string, unknown>)) {
    if (typeof spec !== "object" || spec === null) continue;
    const description = spec as Record<string, unknown>;
    const typeName = String(description.type ?? "any");
    const isRequired = requiredNames.has(name);
    let piece = `${name} (${typeName}, ${isRequired ? "required" : "optional"})`;
    const text = String(description.description ?? "").trim();
    if (text) piece = `${piece}: ${text}`;
    rendered.push(piece);
  }
  return rendered.join("; ");
}

function renderBenchText(tool: CorpusTool): string {
  const description = (tool.description ?? "").trim() || "No description provided.";
  const parts = [`${tool.name}: ${description}`];
  const parameters = renderParameters(tool.parameters);
  if (parameters) parts.push(`Parameters: ${parameters}`);
  return parts.join(" ");
}

// --------------------------------------------------------------------------
// Statistics
// --------------------------------------------------------------------------

function percentile(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return 0;
  const position = (sorted.length - 1) * q;
  const low = Math.floor(position);
  const high = Math.ceil(position);
  if (low === high) return sorted[low];
  return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Percentile bootstrap over queries: the queries we have are a sample. */
function bootstrapCi(values: readonly number[], seed = 20261023): [number, number] {
  if (values.length === 0) return [0, 0];
  const random = mulberry32(seed);
  const means: number[] = [];
  for (let iteration = 0; iteration < 2000; iteration++) {
    let total = 0;
    for (let i = 0; i < values.length; i++) {
      total += values[Math.floor(random() * values.length)];
    }
    means.push(total / values.length);
  }
  means.sort((a, b) => a - b);
  return [percentile(means, 0.025), percentile(means, 0.975)];
}

const hitScore = (k: number) => (row: Row) => (firstHitRank(row, k) > 0 ? 1 : 0);
const mrrScore = (row: Row) => {
  const rank = firstHitRank(row, MRR_DEPTH);
  return rank > 0 ? 1 / rank : 0;
};

/**
 * Paired bootstrap: both systems answered the *same* queries, so resampling
 * queries and averaging the per-query difference gives a far tighter interval
 * on "which one is better" than comparing two marginal intervals.
 */
function pairedDelta(
  a: readonly Row[],
  b: readonly Row[],
  score: (row: Row) => number,
  seed = 20261024,
) {
  const diffs = a.map((row, i) => score(row) - score(b[i]));
  const random = mulberry32(seed);
  const means: number[] = [];
  for (let iteration = 0; iteration < 2000; iteration++) {
    let total = 0;
    for (let i = 0; i < diffs.length; i++) total += diffs[Math.floor(random() * diffs.length)];
    means.push(total / diffs.length);
  }
  means.sort((x, y) => x - y);
  return {
    delta: diffs.reduce((sum, value) => sum + value, 0) / diffs.length,
    ci95: [percentile(means, 0.025), percentile(means, 0.975)],
    wins: diffs.filter((value) => value > 1e-9).length,
    losses: diffs.filter((value) => value < -1e-9).length,
    ties: diffs.filter((value) => Math.abs(value) <= 1e-9).length,
  };
}

function pairedReport(a: readonly Row[], b: readonly Row[]) {
  return {
    recall_at_1: pairedDelta(a, b, hitScore(1)),
    recall_at_4: pairedDelta(a, b, hitScore(4)),
    recall_at_8: pairedDelta(a, b, hitScore(8)),
    mrr_at_8: pairedDelta(a, b, mrrScore),
    ndcg_at_10: pairedDelta(a, b, (row) => ndcgAt(row, 10)),
  };
}

/** FNV-1a, used to split queries into a dev and a test half by identifier. */
function fnv(text: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

interface Row {
  id: string;
  category: string;
  expected: string[];
  ranked: string[];
  ms: number;
}

function firstHitRank(row: Row, k: number): number {
  const window = row.ranked.slice(0, k);
  for (let i = 0; i < window.length; i++) {
    if (row.expected.includes(window[i])) return i + 1;
  }
  return 0;
}

/**
 * Binary-gain nDCG, the metric ToolBench's retrieval track reports. Recall
 * answers "is a gold in the window"; nDCG also asks where it sits, which is
 * what matters once a suite has several gold APIs per query.
 */
function ndcgAt(row: Row, k: number): number {
  const window = row.ranked.slice(0, k);
  let dcg = 0;
  for (let i = 0; i < window.length; i++) {
    if (row.expected.includes(window[i])) dcg += 1 / Math.log2(i + 2);
  }
  const ideal = Math.min(row.expected.length, k);
  let idcg = 0;
  for (let i = 1; i <= ideal; i++) idcg += 1 / Math.log2(i + 1);
  return idcg === 0 ? 0 : dcg / idcg;
}

function summarize(rows: readonly Row[]) {
  const at1 = rows.map((row) => (firstHitRank(row, 1) > 0 ? 1 : 0));
  const at4 = rows.map((row) => (firstHitRank(row, 4) > 0 ? 1 : 0));
  const at8 = rows.map((row) => (firstHitRank(row, 8) > 0 ? 1 : 0));
  const reciprocal = rows.map((row) => {
    const rank = firstHitRank(row, MRR_DEPTH);
    return rank > 0 ? 1 / rank : 0;
  });
  const ndcg5 = rows.map((row) => ndcgAt(row, 5));
  const ndcg10 = rows.map((row) => ndcgAt(row, 10));
  const latencies = rows.map((row) => row.ms).sort((a, b) => a - b);
  const mean = (values: readonly number[]) =>
    values.length === 0 ? 0 : values.reduce((sum, value) => sum + value, 0) / values.length;

  return {
    recall_at_1: mean(at1),
    recall_at_4: mean(at4),
    recall_at_8: mean(at8),
    mrr_at_8: mean(reciprocal),
    ndcg_at_5: mean(ndcg5),
    ndcg_at_10: mean(ndcg10),
    latency_ms: {
      p50: percentile(latencies, 0.5),
      p95: percentile(latencies, 0.95),
      mean: mean(latencies),
    },
    ci95: {
      recall_at_1: bootstrapCi(at1),
      recall_at_4: bootstrapCi(at4),
      recall_at_8: bootstrapCi(at8),
      mrr_at_8: bootstrapCi(reciprocal),
    },
  };
}

// --------------------------------------------------------------------------
// Runners
// --------------------------------------------------------------------------

type Runner = (query: string) => Promise<string[]>;

interface ConfigSpec {
  id: string;
  label: string;
  /**
   * Which document text to index. `pi-v3` is the shipped shape: the same text
   * plus a second dense view over the property names.
   */
  text: "pi" | "bench" | "pi-v3";
  ranker:
    | "pi-bm25"
    | "cjk-bm25"
    | "dense"
    | "fts"
    | "sparse"
    | "hybrid"
    | "rrf"
    | "hybrid-variant"
    | "hybrid-cjk";
  /** FTS tokenizer override; omitted means the shipped standard + stemmer. */
  fts?: FtsOptions;
  /**
   * Which embedder produced the dense vectors. Omitted means the local
   * transformers.js model; `bailian` calls Model Studio over the network and
   * needs `BAILIAN_API_KEY`. Vectors from different models are not
   * interchangeable, so a remote row always gets its own store.
   */
  embed?: "bailian";
  /**
   * A local model from `src/model.ts`, by alias (`potion`, `qwen3`, `gemma`) or
   * full repo id. Resolved through `localBackend`, so the row gets the same
   * pooling, prefixes and embedder the extension would use — including the
   * document prefix EmbeddingGemma needs, which is part of the store key.
   */
  model?: string;
  /**
   * Explicit fusion weights. Omitted means the index's shipped defaults
   * (0.20 / 0.40 / 0.40 on a name-view store).
   */
  weights?: { dense: number; name: number; lexical: number };
  /**
   * Prepended to the query only, never to the documents. Some embedders are
   * instruction-aware and want a task sentence on the query side.
   *
   * This wraps the whole search, so the lexical channel sees the instruction too
   * — the way the first qwen rows in §5.3 were measured. `densePrefix` is the
   * shipped behavior, where only the dense query carries it.
   */
  queryPrefix?: string;
  /**
   * Instruction handed to the index, which applies it to the dense query only.
   * This is what the extension does with an instruction-aware embedder.
   */
  densePrefix?: string;
  /**
   * Disk namespace for this tokenizer. The tokenizer is baked into the index,
   * so each variant needs its own store; without it the configs would rebuild
   * the same directory on every switch.
   */
  indexSuffix?: string;
  /**
   * Per-channel candidate pool fed to the fusion step. Rows without it use
   * `OVERFETCH` (16), the pool the extension shipped before §5; 64 is what it
   * ships now. The sweep answers "how much of the R@8 ceiling is just the pool
   * being small?".
   */
  pool?: number;
  /** Fusion-variant knobs, only read by the `hybrid-variant` ranker. */
  hybrid?: HybridOptions;
}

/**
 * Qwen's embedding models are instruction-aware: the recommended shape is a task
 * sentence on the query side and plain documents. Kept here so every instructed
 * row sends exactly the same string.
 */
const QWEN_INSTRUCT =
  "Instruct: Given a user request, retrieve the tool whose description performs it\nQuery: ";

const CONFIGS: ConfigSpec[] = [
  { id: "bm25_pi", label: "Pi built-in BM25 (baseline)", text: "pi", ranker: "pi-bm25" },
  {
    id: "bm25_cjk",
    label: "Extension BM25 fallback (CJK tokenizer)",
    text: "pi",
    ranker: "cjk-bm25",
  },
  { id: "zvec_dense", label: "zvec dense only", text: "pi", ranker: "dense" },
  { id: "zvec_fts", label: "zvec FTS only (native BM25)", text: "pi", ranker: "fts" },
  {
    id: "zvec_fts_ngram",
    label: "zvec FTS only, ngram(3,3) tokenizer",
    text: "pi",
    ranker: "fts",
    fts: { tokenizer: "ngram", extra: { ngram_min: 3, ngram_max: 3 } },
    indexSuffix: "ngram3",
  },
  {
    id: "zvec_fts_jieba",
    label: "zvec FTS only, jieba tokenizer",
    text: "pi",
    ranker: "fts",
    fts: { tokenizer: "jieba" },
    indexSuffix: "jieba",
  },
  { id: "zvec_sparse", label: "zvec sparse only (TF-IDF, replaced)", text: "pi", ranker: "sparse" },
  {
    id: "zvec_hybrid",
    label: "zvec hybrid 0.5/0.5, pool 16 (pre-change default)",
    text: "pi",
    ranker: "hybrid",
  },
  {
    id: "zvec_hybrid_ngram",
    label: "zvec hybrid 0.5/0.5, ngram(3,3) tokenizer",
    text: "pi",
    ranker: "hybrid",
    fts: { tokenizer: "ngram", extra: { ngram_min: 3, ngram_max: 3 } },
    indexSuffix: "ngram3",
  },
  {
    id: "zvec_hybrid_ngram23",
    label: "zvec hybrid 0.5/0.5, ngram(2,3) tokenizer",
    text: "pi",
    ranker: "hybrid",
    fts: { tokenizer: "ngram", extra: { ngram_min: 2, ngram_max: 3 } },
    indexSuffix: "ngram23",
  },
  {
    id: "zvec_hybrid_ngram44",
    label: "zvec hybrid 0.5/0.5, ngram(4,4) tokenizer",
    text: "pi",
    ranker: "hybrid",
    fts: { tokenizer: "ngram", extra: { ngram_min: 4, ngram_max: 4 } },
    indexSuffix: "ngram4",
  },
  {
    id: "zvec_hybrid_ngram44_p64",
    label: "zvec hybrid 0.5/0.5, ngram(4,4) tokenizer, pool 64",
    text: "pi",
    ranker: "hybrid",
    pool: 64,
    fts: { tokenizer: "ngram", extra: { ngram_min: 4, ngram_max: 4 } },
    indexSuffix: "ngram4",
  },
  {
    id: "zvec_hybrid_ngram_nostem",
    label: "zvec hybrid 0.5/0.5, ngram(3,3), no stemmer",
    text: "pi",
    ranker: "hybrid",
    fts: {
      tokenizer: "ngram",
      filters: ["lowercase"],
      extra: { ngram_min: 3, ngram_max: 3 },
    },
    indexSuffix: "ngram3-nostem",
  },
  {
    id: "zvec_hybrid_jieba",
    label: "zvec hybrid 0.5/0.5, jieba tokenizer",
    text: "pi",
    ranker: "hybrid",
    fts: { tokenizer: "jieba" },
    indexSuffix: "jieba",
  },
  {
    id: "zvec_rrf",
    label: "zvec hybrid, reciprocal rank fusion (k=60)",
    text: "pi",
    ranker: "rrf",
  },
  {
    id: "zvec_hybrid_benchtext",
    label: "zvec hybrid on repository render_tool_text",
    text: "bench",
    ranker: "hybrid",
  },
  // --- candidate-pool sweep ------------------------------------------------
  // Same ranker, same documents, same tokenizer; only the number of candidates
  // each channel contributes to the fusion changes.
  {
    id: "zvec_dense_p256",
    label: "zvec dense only, pool 256",
    text: "pi",
    ranker: "dense",
    pool: 256,
  },
  {
    id: "zvec_fts_p256",
    label: "zvec FTS only, pool 256",
    text: "pi",
    ranker: "fts",
    pool: 256,
  },
  {
    id: "zvec_hybrid_p32",
    label: "zvec hybrid 0.5/0.5, pool 32",
    text: "pi",
    ranker: "hybrid",
    pool: 32,
  },
  {
    id: "zvec_hybrid_p64",
    label: "zvec hybrid 0.5/0.5, pool 64 (shipped)",
    text: "pi",
    ranker: "hybrid",
    pool: 64,
  },
  // ToolBench's queries are long, multi-gold narratives and the API names are
  // the strongest signal in them, so the BFCL 0.5/0.5 split may over-weight
  // the dense channel. Same pool and store, only the weights move.
  {
    id: "zvec_hybrid_l60",
    label: "zvec hybrid 0.40/0.60, pool 64",
    text: "pi",
    ranker: "hybrid",
    pool: 64,
    weights: { dense: 0.4, name: 0, lexical: 0.6 },
  },
  {
    id: "zvec_hybrid_l70",
    label: "zvec hybrid 0.30/0.70, pool 64",
    text: "pi",
    ranker: "hybrid",
    pool: 64,
    weights: { dense: 0.3, name: 0, lexical: 0.7 },
  },
  {
    id: "zvec_hybrid_l80",
    label: "zvec hybrid 0.20/0.80, pool 64",
    text: "pi",
    ranker: "hybrid",
    pool: 64,
    weights: { dense: 0.2, name: 0, lexical: 0.8 },
  },
  // The weight sweep only says how much of the fused score should come from the
  // lexical channel; it cannot fix the channel itself. `bm25_cjk` beats every
  // fused row on ToolBench, so these rows swap the lexical channel from zvec's
  // FTS to the extension's own BM25 and leave everything else untouched.
  {
    id: "zvec_hybrid_cjk",
    label: "zvec dense + extension BM25 0.50/0.50, pool 64",
    text: "pi",
    ranker: "hybrid-cjk",
    pool: 64,
  },
  {
    id: "zvec_hybrid_cjk_l60",
    label: "zvec dense + extension BM25 0.40/0.60, pool 64",
    text: "pi",
    ranker: "hybrid-cjk",
    pool: 64,
    weights: { dense: 0.4, name: 0, lexical: 0.6 },
  },
  {
    id: "zvec_hybrid_cjk_l40",
    label: "zvec dense + extension BM25 0.60/0.40, pool 64",
    text: "pi",
    ranker: "hybrid-cjk",
    pool: 64,
    weights: { dense: 0.6, name: 0, lexical: 0.4 },
  },
  // The v3 default: one store, one text field, two dense vector fields, and the
  // 0.20/0.40/0.40 split the ablation in `run_params.ts` arrived at. Same pool
  // as the row above, so the two differ only in the document view and weights.
  {
    id: "zvec_hybrid_two_views",
    label: "zvec hybrid, two dense views 0.20/0.40/0.40, pool 64 (v3 shipped)",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
  },
  // The shipped ranker with a stronger embedder: same documents, same three
  // lists, same weights, but Bailian's `qwen3.7-text-embedding` (1024-d) instead
  // of the local 384-d MiniLM. Own store — the signature mixes in the model id.
  {
    id: "zvec_hybrid_two_views_qwen",
    label: "zvec hybrid, two dense views, qwen3.7-text-embedding 1024-d, pool 64",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
  },
  // Dense only, so the embedder swap is visible without the BM25 channel.
  {
    id: "zvec_dense_qwen",
    label: "zvec dense only, qwen3.7-text-embedding 1024-d",
    text: "pi",
    ranker: "dense",
    embed: "bailian",
    indexSuffix: "qwen",
  },
  // The 0.20/0.40/0.40 split was chosen when the dense list came from a 384-d
  // local model — the weaker channel. A 1024-d embedder changes that balance, so
  // re-check the dense share with names:lexical held at 1:1. Selection reads the
  // dev half only (same `fnv(id) % 2` split as the fusion sweep).
  {
    id: "zvec_qwen_d30_n35_l35",
    label: "qwen 1024-d, dense 0.30 / names 0.35 / lexical 0.35",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
    weights: { dense: 0.3, name: 0.35, lexical: 0.35 },
  },
  {
    id: "zvec_qwen_d40_n30_l30",
    label: "qwen 1024-d, dense 0.40 / names 0.30 / lexical 0.30",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
    weights: { dense: 0.4, name: 0.3, lexical: 0.3 },
  },
  {
    id: "zvec_qwen_d50_n25_l25",
    label: "qwen 1024-d, dense 0.50 / names 0.25 / lexical 0.25",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
    weights: { dense: 0.5, name: 0.25, lexical: 0.25 },
  },
  // Qwen's embedding family is instruction-aware: a task sentence on the query
  // side, plain documents. One row, to see whether it buys anything here.
  {
    id: "zvec_qwen_instruct",
    label: "qwen 1024-d, shipped weights, query instruction",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
    queryPrefix: QWEN_INSTRUCT,
  },
  // The two levers so far are orthogonal (denser fusion, query instruction), so
  // try them together instead of assuming the shipped weights still fit.
  {
    id: "zvec_qwen_instruct_d40",
    label: "qwen 1024-d, dense 0.40 / names 0.30 / lexical 0.30, query instruction",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
    queryPrefix: QWEN_INSTRUCT,
    weights: { dense: 0.4, name: 0.3, lexical: 0.3 },
  },
  {
    id: "zvec_qwen_instruct_d50",
    label: "qwen 1024-d, dense 0.50 / names 0.25 / lexical 0.25, query instruction",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
    queryPrefix: QWEN_INSTRUCT,
    weights: { dense: 0.5, name: 0.25, lexical: 0.25 },
  },
  // The dense share keeps paying up to 0.5; two more steps to find where it
  // stops, then pick on the dev half only.
  {
    id: "zvec_qwen_instruct_d60",
    label: "qwen 1024-d, dense 0.60 / names 0.20 / lexical 0.20, query instruction",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
    queryPrefix: QWEN_INSTRUCT,
    weights: { dense: 0.6, name: 0.2, lexical: 0.2 },
  },
  {
    id: "zvec_qwen_instruct_d70",
    label: "qwen 1024-d, dense 0.70 / names 0.15 / lexical 0.15, query instruction",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
    queryPrefix: QWEN_INSTRUCT,
    weights: { dense: 0.7, name: 0.15, lexical: 0.15 },
  },
  // The same weights with the instruction on the dense query alone — what the
  // extension ships. The rows above prefix the whole search, FTS included.
  {
    id: "zvec_qwen_denseprefix_d70",
    label: "qwen 1024-d, dense 0.70 / names 0.15 / lexical 0.15, instruction on dense only",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
    densePrefix: QWEN_INSTRUCT,
    weights: { dense: 0.7, name: 0.15, lexical: 0.15 },
  },
  {
    id: "zvec_qwen_denseprefix",
    label: "qwen 1024-d, shipped weights, instruction on dense only",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
    densePrefix: QWEN_INSTRUCT,
  },
  // Where does the dense channel stop carrying the row? One more step, then the
  // degenerate ends: full view alone, and the name view alone. A weight of 0
  // drops that channel from the fusion entirely.
  {
    id: "zvec_qwen_instruct_d85",
    label: "qwen 1024-d, dense 0.85 / names 0.075 / lexical 0.075, query instruction",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
    queryPrefix: QWEN_INSTRUCT,
    weights: { dense: 0.85, name: 0.075, lexical: 0.075 },
  },
  {
    id: "zvec_qwen_instruct_dense_only",
    label: "qwen 1024-d, full-view dense only, query instruction",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
    queryPrefix: QWEN_INSTRUCT,
    weights: { dense: 1, name: 0, lexical: 0 },
  },
  {
    id: "zvec_qwen_instruct_names_only",
    label: "qwen 1024-d, name-view dense only, query instruction",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen",
    queryPrefix: QWEN_INSTRUCT,
    weights: { dense: 0, name: 1, lexical: 0 },
  },
  // The same rows at 2048-d, the widest vector the service accepts. Its own
  // store: the signature records the model id, not the embedding width.
  {
    id: "zvec_qwen2048_instruct",
    label: "qwen 2048-d, shipped weights, query instruction",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen2048",
    queryPrefix: QWEN_INSTRUCT,
  },
  {
    id: "zvec_qwen2048_instruct_d50",
    label: "qwen 2048-d, dense 0.50 / names 0.25 / lexical 0.25, query instruction",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    embed: "bailian",
    indexSuffix: "qwen2048",
    queryPrefix: QWEN_INSTRUCT,
    weights: { dense: 0.5, name: 0.25, lexical: 0.25 },
  },
  {
    id: "zvec_hybrid_p128",
    label: "zvec hybrid 0.5/0.5, pool 128",
    text: "pi",
    ranker: "hybrid",
    pool: 128,
  },
  {
    id: "zvec_hybrid_p256",
    label: "zvec hybrid 0.5/0.5, pool 256",
    text: "pi",
    ranker: "hybrid",
    pool: 256,
  },
  {
    id: "zvec_rrf_p64",
    label: "zvec hybrid RRF (k=60), pool 64",
    text: "pi",
    ranker: "rrf",
    pool: 64,
  },
  {
    id: "zvec_rrf_p256",
    label: "zvec hybrid RRF (k=60), pool 256",
    text: "pi",
    ranker: "rrf",
    pool: 256,
  },
  // --- fusion arithmetic at a wide pool ------------------------------------
  // Same candidate lists as `zvec_hybrid_p128`; only the arithmetic that turns
  // two ranked lists into one changes.
  {
    id: "zvec_h_p128_t8",
    label: "pool 128, min-max scaled on each channel's top 8",
    text: "pi",
    ranker: "hybrid-variant",
    pool: 128,
    hybrid: { norm: "topm", topM: 8 },
  },
  {
    id: "zvec_h_p128_t16",
    label: "pool 128, min-max scaled on each channel's top 16",
    text: "pi",
    ranker: "hybrid-variant",
    pool: 128,
    hybrid: { norm: "topm", topM: 16 },
  },
  {
    id: "zvec_h_p128_t32",
    label: "pool 128, min-max scaled on each channel's top 32",
    text: "pi",
    ranker: "hybrid-variant",
    pool: 128,
    hybrid: { norm: "topm", topM: 32 },
  },
  {
    id: "zvec_h_p128_z",
    label: "pool 128, z-score fusion",
    text: "pi",
    ranker: "hybrid-variant",
    pool: 128,
    hybrid: { norm: "zscore" },
  },
  {
    id: "zvec_h_p128_b10",
    label: "pool 128, FTS top-8 hit bonus 0.10",
    text: "pi",
    ranker: "hybrid-variant",
    pool: 128,
    hybrid: { norm: "hitbonus", topM: 8, bonus: 0.1 },
  },
  {
    id: "zvec_h_p128_b20",
    label: "pool 128, FTS top-8 hit bonus 0.20",
    text: "pi",
    ranker: "hybrid-variant",
    pool: 128,
    hybrid: { norm: "hitbonus", topM: 8, bonus: 0.2 },
  },
  // --- local embedding models, one corpus, one pool ------------------------
  // One row per (model × weight split), cheapest model first. The comparison is
  // paired against `bm25_pi`, and the two splits answer a second question: does
  // a different embedder want a different dense share, or was 0.20/0.40/0.40
  // always about how weak the 384-d channel was? MiniLM's 0.20/0.40/0.40 row is
  // `zvec_hybrid_two_views`; the 0.70 row is here so the matrix is complete.
  {
    id: "zvec_hybrid_two_views_d70",
    label: "MiniLM 384-d, two views 0.70/0.15/0.15",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    weights: { dense: 0.7, name: 0.15, lexical: 0.15 },
  },
  {
    id: "zvec_potion_two_views",
    label: "potion-code 16M 256-d (static), two views 0.20/0.40/0.40",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    model: "potion",
    indexSuffix: "potion",
  },
  {
    id: "zvec_potion_two_views_d70",
    label: "potion-code 16M 256-d (static), two views 0.70/0.15/0.15",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    model: "potion",
    indexSuffix: "potion",
    weights: { dense: 0.7, name: 0.15, lexical: 0.15 },
  },
  {
    id: "zvec_bekko_two_views",
    label: "Bekko static 256-d (INT8), two views 0.20/0.40/0.40",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    model: "bekko",
    indexSuffix: "bekko",
  },
  {
    id: "zvec_bekko_two_views_d70",
    label: "Bekko static 256-d (INT8), two views 0.70/0.15/0.15",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    model: "bekko",
    indexSuffix: "bekko",
    weights: { dense: 0.7, name: 0.15, lexical: 0.15 },
  },
  {
    id: "zvec_gemma_two_views",
    label: "EmbeddingGemma 300M 768-d, two views 0.20/0.40/0.40",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    model: "gemma",
    indexSuffix: "gemma3",
  },
  {
    id: "zvec_gemma_two_views_d70",
    label: "EmbeddingGemma 300M 768-d, two views 0.70/0.15/0.15",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    model: "gemma",
    indexSuffix: "gemma3",
    weights: { dense: 0.7, name: 0.15, lexical: 0.15 },
  },
  {
    id: "zvec_qwen3_two_views",
    label: "Qwen3-Embedding 0.6B 1024-d, two views 0.20/0.40/0.40",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    model: "qwen3",
    indexSuffix: "qwen3-local",
  },
  {
    id: "zvec_qwen3_two_views_d70",
    label: "Qwen3-Embedding 0.6B 1024-d, two views 0.70/0.15/0.15",
    text: "pi-v3",
    ranker: "hybrid",
    pool: 64,
    model: "qwen3",
    indexSuffix: "qwen3-local",
    weights: { dense: 0.7, name: 0.15, lexical: 0.15 },
  },
];
interface Scored {
  id: string;
  score: number;
}

type HybridNorm = "minmax" | "topm" | "zscore" | "hitbonus";

interface HybridOptions {
  norm: HybridNorm;
  /** For `topm`: how many candidates per channel enter the normalization. */
  topM?: number;
  /** For `hitbonus`: additive bonus for an id inside the FTS top-M. */
  bonus?: number;
  denseWeight?: number;
  lexicalWeight?: number;
}

/**
 * z-score normalization. Unlike min-max it does not stretch whatever the
 * channel's worst candidate happens to score into a full [0,1] range, which is
 * exactly what goes wrong when the pool grows and the tail gets long.
 */
function zScores(hits: readonly Scored[]): Map<string, number> {
  const out = new Map<string, number>();
  if (hits.length === 0) return out;
  let sum = 0;
  for (const hit of hits) sum += hit.score;
  const mean = sum / hits.length;
  let variance = 0;
  for (const hit of hits) variance += (hit.score - mean) ** 2;
  const std = Math.sqrt(variance / hits.length) || 1;
  for (const hit of hits) out.set(hit.id, (hit.score - mean) / std);
  return out;
}

/**
 * Min-max, but with the scale estimated from the channel's top-M only.
 * Candidates past M keep their place in the merge; they just score 0 once
 * clamped, instead of deciding where the bottom of the scale sits.
 */
function normalizeAgainst(
  hits: readonly Scored[],
  scaleHits: readonly Scored[],
): Map<string, number> {
  const out = new Map<string, number>();
  if (hits.length === 0) return out;
  let lo = Number.POSITIVE_INFINITY;
  let hi = Number.NEGATIVE_INFINITY;
  for (const hit of scaleHits.length > 0 ? scaleHits : hits) {
    if (hit.score < lo) lo = hit.score;
    if (hit.score > hi) hi = hit.score;
  }
  const span = hi - lo || 1;
  for (const hit of hits) {
    const value = (hit.score - lo) / span;
    out.set(hit.id, value < 0 ? 0 : value > 1 ? 1 : value);
  }
  return out;
}

/**
 * Fusion variants explored against a *large* candidate pool.
 *
 * With a pool of 16 the min-max sum was fine; at 128 the two channels bring
 * long tails in and the normalization scale is set by candidates nobody will
 * ever see. These four knobs test whether that is where the remaining recall
 * goes. Nothing here changes retrieval itself: same candidates, new arithmetic.
 */
function rankHybridVariant(
  dense: readonly Scored[],
  lexical: readonly Scored[],
  options: HybridOptions,
  k: number,
): string[] {
  if (lexical.length === 0) return dense.slice(0, k).map((hit) => hit.id);
  const denseWeight = options.denseWeight ?? 0.5;
  const lexicalWeight = options.lexicalWeight ?? 0.5;
  const topM = options.topM ?? 16;

  let denseScores: Map<string, number>;
  let lexicalScores: Map<string, number>;
  if (options.norm === "zscore") {
    denseScores = zScores(dense);
    lexicalScores = zScores(lexical);
  } else if (options.norm === "topm") {
    denseScores = normalizeAgainst(dense, dense.slice(0, topM));
    lexicalScores = normalizeAgainst(lexical, lexical.slice(0, topM));
  } else {
    denseScores = normalizeScores(dense);
    lexicalScores = normalizeScores(lexical);
  }

  const bonus = options.norm === "hitbonus" ? (options.bonus ?? 0.1) : 0;
  const bonusIds = new Set(lexical.slice(0, topM).map((hit) => hit.id));
  const merged = new Map<string, number>();
  for (const id of new Set([...denseScores.keys(), ...lexicalScores.keys()])) {
    const score =
      denseWeight * (denseScores.get(id) ?? 0) +
      lexicalWeight * (lexicalScores.get(id) ?? 0) +
      (bonus > 0 && bonusIds.has(id) ? bonus : 0);
    merged.set(id, score);
  }
  return [...merged.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, k)
    .map(([id]) => id);
}

function sparseDotRank(
  space: SparseSpace,
  docVectors: readonly SparseVector[],
  ids: readonly string[],
  query: string,
  limit: number,
): string[] {
  const queryVector = space.transform(query);
  const terms = Object.entries(queryVector) as Array<[string, number]>;
  if (terms.length === 0) return [];
  const scored: Array<{ id: string; score: number }> = [];
  for (let i = 0; i < docVectors.length; i++) {
    const document = docVectors[i];
    let score = 0;
    for (const [index, weight] of terms) {
      const value = document[Number(index)];
      if (value) score += weight * value;
    }
    if (score > 0) scored.push({ id: ids[i], score });
  }
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, limit).map((hit) => hit.id);
}

async function main() {
  if (!existsSync(CORPUS_PATH) || !existsSync(QUERIES_PATH)) {
    throw new Error("run export_dataset.py first: corpus.json / queries.json are missing");
  }
  const corpus = JSON.parse(readFileSync(CORPUS_PATH, "utf8")) as CorpusTool[];
  const queries = JSON.parse(readFileSync(QUERIES_PATH, "utf8")) as QueryItem[];
  // `BENCH_LIMIT=5` ranks a prefix only; the index still covers the whole corpus.
  const queryLimit = Number(process.env.BENCH_LIMIT ?? 0);
  if (Number.isFinite(queryLimit) && queryLimit > 0) queries.splice(queryLimit);
  if (queries.length === 0) throw new Error(`no queries in ${QUERIES_PATH}`);

  // --- document text ------------------------------------------------------
  // Two texts, on purpose. `repoDocs` is what the zvec channels index: name,
  // name words, description, params, namespace — one text field, because that
  // is all zvec's FTS takes. `piDocs` is what Pi itself ranks: Pi 1.5.0 moved
  // the tool name out of the text and into a separate field the ranker weights
  // 3x, so putting it in both places would count it twice.
  const repoDocs: ToolDocument[] = corpus.map((tool) => ({
    id: tool.id,
    text: buildDocument(tool),
  }));
  // The two-view corpus the extension now builds: same `text`, plus the
  // property-name view for the second vector field.
  const repoV3Docs: ToolDocument[] = corpus.map((tool) => ({
    id: tool.id,
    text: buildDocument(tool),
    names: buildNameDocument(tool),
  }));
  const benchDocs: ToolDocument[] = corpus.map((tool) => ({
    id: tool.id,
    text: renderBenchText(tool),
  }));

  // --- the installed Pi: its ranker and its document builder --------------
  const piModule = (await import(pathToFileURL(PI_TOOL_JS).href)) as Record<string, unknown>;
  const createPiDocument = piModule.createToolSearchDocument as
    ((tool: CorpusTool, namespace?: unknown) => { name: string; text: string }) | undefined;
  const PiRankerClass = piModule.Bm25Ranker as (new () => PiRanker) | undefined;
  if (typeof createPiDocument !== "function" || typeof PiRankerClass !== "function") {
    throw new Error(`${PI_TOOL_JS} exports no createToolSearchDocument / Bm25Ranker`);
  }
  const piDocs: PiDocument[] = corpus.map((tool) => ({
    name: tool.id,
    text: createPiDocument(tool, tool.namespace).text,
  }));

  // --- what the two texts differ by ---------------------------------------
  // Identical, or identical once our name prefix is stripped, or genuinely
  // different. The middle bucket is the interesting one: it says the fusion
  // input differs from Pi's by the name and nothing else.
  const namePrefix = (tool: CorpusTool) => `${tool.name} ${tool.name.replaceAll("_", " ")} `;
  const agreed: string[] = [];
  const nameOnly: string[] = [];
  const differs: string[] = [];
  for (const tool of corpus) {
    const upstream = createPiDocument(tool, tool.namespace).text;
    const repo = buildDocument(tool);
    if (repo === upstream) agreed.push(tool.id);
    else if (repo.slice(namePrefix(tool).length) === upstream) nameOnly.push(tool.id);
    else differs.push(tool.id);
  }
  const documentDiff = {
    checked: corpus.length,
    identical: agreed.length,
    differs_only_by_name_prefix: nameOnly.length,
    substantive_differences: differs.length,
    examples: differs.slice(0, 10),
    source: `imported Pi createToolSearchDocument (${PI_TOOL_JS})`,
  };

  const piRanker = new PiRankerClass();

  // --- indexes ------------------------------------------------------------
  // One index per document-text flavour *and per tokenizer*, opened *fresh per
  // configuration*: the index keeps a per-query embedding cache, and sharing it
  // across configs would hand later configurations a free ride on latency. The
  // tokenizer is fixed when the store is written, so a variant gets its own
  // directory instead of thrashing a shared one.
  mkdirSync(STORE_DIR, { recursive: true });
  if (process.env.REBUILD === "1") {
    for (const entry of readdirSync(STORE_DIR))
      if (
        entry.startsWith("pi-text") ||
        entry.startsWith("pi-v3-text") ||
        entry.startsWith("bench-text")
      )
        rmSync(join(STORE_DIR, entry), { recursive: true, force: true });
  }
  const indexBuild: Record<string, { origin: string; build_ms: number }> = {};
  async function openIndex(kind: ConfigSpec["text"], config?: ConfigSpec): Promise<ZvecToolIndex> {
    const documents = kind === "bench" ? benchDocs : kind === "pi-v3" ? repoV3Docs : repoDocs;
    const name = `${kind}-text${config?.indexSuffix ? `-${config.indexSuffix}` : ""}`;
    const remote = config?.embed === "bailian";
    // A named local model goes through the same wiring the extension uses, so a
    // benchmark row cannot disagree with a shipped install about pooling,
    // prefixes or the store key. Omitted keeps the lazy default (MiniLM).
    const local = config?.model ? localBackend(config.model) : undefined;
    const index = await ZvecToolIndex.openOrBuild(
      documents,
      join(STORE_DIR, name),
      join(STORE_DIR, `${name}.meta.json`),
      {
        fts: config?.fts,
        embedFn: remote ? bailianEmbed : local?.embedFn,
        modelId: remote ? BAILIAN_MODEL : local?.modelId,
        queryPrefix: config?.densePrefix ?? local?.queryPrefix,
        docPrefix: local?.docPrefix,
      },
    );
    if (index.isFallback) {
      throw new Error(
        `zvec index unavailable for ${name}; refusing to report a BM25 fallback as hybrid`,
      );
    }
    if (!indexBuild[name]) indexBuild[name] = { origin: index.origin, build_ms: index.buildMs };
    return index;
  }

  const sparseSpace = new SparseSpace();
  const sparseVectors = sparseSpace.fitTransform(repoDocs.map((doc) => doc.text));
  const toolIds = corpus.map((tool) => tool.id);

  // --- run ----------------------------------------------------------------
  const results = [];
  const allRows: Record<string, Row[]> = {};
  // `CONFIGS=zvec_hybrid_two_views,bm25_pi` narrows the run to the rows a
  // question is actually about; the full sweep is 40+ configurations and a
  // fresh index per configuration. Keep `bm25_pi` in any subset used for the
  // paired report — it is the baseline every other row is compared against.
  const only = process.env.CONFIGS?.split(",")
    .map((id) => id.trim())
    .filter(Boolean);
  const configs = only ? CONFIGS.filter((config) => only.includes(config.id)) : CONFIGS;
  for (const config of configs) {
    const index =
      config.ranker === "dense" ||
      config.ranker === "fts" ||
      config.ranker === "hybrid" ||
      config.ranker === "rrf" ||
      config.ranker === "hybrid-variant" ||
      config.ranker === "hybrid-cjk"
        ? await openIndex(config.text, config)
        : null;

    // A remote embedder pays a round trip per query. Embed the whole set first,
    // in the service's 20-text batches: the per-query lookup then hits the cache
    // (so the latency column stays the ranker's) and the run does not sit on
    // ~1.7k sequential requests.
    if (config.embed === "bailian") {
      const started = Date.now();
      // Whatever the search path will prepend: the harness wrapper or the
      // index's dense-side instruction. Prefixing the wrong one only moves the
      // requests from here to the first query.
      const prefix = config.queryPrefix ?? config.densePrefix ?? "";
      await bailianEmbed(queries.map((item) => prefix + item.query));
      console.log(
        `  ${config.id}: pre-embedded ${queries.length} queries in ` +
          `${((Date.now() - started) / 1000).toFixed(1)}s ` +
          `(${bailianStats.requests} requests, ${bailianStats.tokens} tokens, ` +
          `${bailianStats.retries} retries)`,
      );
    }

    let runner: Runner;
    const pool = config.pool ?? OVERFETCH;
    switch (config.ranker) {
      case "pi-bm25":
        // Exactly Pi's tool_search: its documents, its ranker, its limit.
        runner = async (query) => piRanker.rank(query, piDocs, FINAL_K).map((hit) => hit.name);
        break;
      case "cjk-bm25":
        runner = async (query) => bm25Rank(query, repoDocs, FINAL_K).map((hit) => hit.name);
        break;
      case "dense":
        runner = async (query) =>
          (await index!.searchDense(query, pool)).slice(0, FINAL_K).map((hit) => hit.id);
        break;
      case "fts":
        runner = async (query) =>
          (await index!.searchLexical(query, pool)).slice(0, FINAL_K).map((hit) => hit.id);
        break;
      case "sparse":
        runner = async (query) =>
          sparseDotRank(sparseSpace, sparseVectors, toolIds, query, FINAL_K);
        break;
      case "hybrid":
        runner = async (query) => {
          const weights = config.weights;
          return (
            await index!.searchWith(query, pool, {
              denseWeight: weights?.dense,
              lexicalWeight: weights?.lexical,
              nameWeight: weights?.name,
            })
          )
            .slice(0, FINAL_K)
            .map((hit) => hit.name);
        };
        break;
      case "rrf":
        runner = async (query) =>
          (await index!.searchWith(query, pool, { fusion: "rrf" }))
            .slice(0, FINAL_K)
            .map((hit) => hit.name);
        break;
      case "hybrid-variant": {
        const hybrid = config.hybrid!;
        runner = async (query) => {
          const [denseHits, lexicalHits] = await Promise.all([
            index!.searchDense(query, pool),
            index!.searchLexical(query, pool),
          ]);
          return rankHybridVariant(denseHits, lexicalHits, hybrid, FINAL_K);
        };
        break;
      }
      case "hybrid-cjk": {
        // Same fusion arithmetic as the shipped hybrid, but the lexical channel
        // is the extension's own BM25 fallback rather than zvec's FTS. zvec
        // tokenizes `Get_Property_Details` into generic words, so an identifier
        // match has to be reassembled; `tokenizeContent` keeps it whole and adds
        // CJK bigrams on top.
        const weights = config.weights ?? { dense: 0.5, name: 0, lexical: 0.5 };
        runner = async (query) => {
          const denseHits = await index!.searchDense(query, pool);
          const lexicalHits = bm25Rank(query, repoDocs, pool).map((hit) => ({
            id: hit.name,
            score: hit.score,
          }));
          return rankHybridVariant(
            denseHits,
            lexicalHits,
            { norm: "minmax", denseWeight: weights.dense, lexicalWeight: weights.lexical },
            FINAL_K,
          );
        };
        break;
      }
    }

    // Instruction-aware embedders take a task sentence on the query side only;
    // the store's documents stay as built.
    if (config.queryPrefix) {
      const plain = runner;
      const prefix = config.queryPrefix;
      runner = async (query) => plain(prefix + query);
    }

    // Warm the path so the first query is not paying model load / JIT.
    await runner(queries[0].query);

    const rows: Row[] = [];
    for (const item of queries) {
      const started = process.hrtime.bigint();
      const hits = await runner(item.query);
      const ms = Number(process.hrtime.bigint() - started) / 1e6;
      const catalog = item.catalog;
      const ranked = catalog ? hits.filter((id) => catalog.includes(id)) : hits;
      const expected = catalog ? item.expected.filter((id) => catalog.includes(id)) : item.expected;
      rows.push({ id: item.id, category: item.category, expected, ranked, ms });
    }
    index?.close();
    // A question with no right tool cannot be scored by recall, and none of
    // these rankers can abstain, so they are counted and left out of the
    // metrics. Abstention belongs to the router, not to the retriever.
    const answerable = rows.filter((row) => row.expected.length > 0);
    allRows[config.id] = answerable;

    const categories = [...new Set(answerable.map((row) => row.category))].sort();
    const byCategory: Record<string, ReturnType<typeof summarize>> = {};
    for (const category of categories) {
      byCategory[category] = summarize(answerable.filter((row) => row.category === category));
    }

    const summary = summarize(answerable);
    results.push({
      id: config.id,
      label: config.label,
      text:
        config.text === "pi"
          ? "buildDocument (Pi createToolSearchDocument)"
          : "render_tool_text (_embeddings.py)",
      ranker: config.ranker,
      embed_model: config.embed === "bailian" ? BAILIAN_MODEL : currentModelId(),
      fts: config.fts ?? { tokenizer: "standard", filters: ["lowercase", "stemmer"] },
      overall: summary,
      by_category: byCategory,
      queries_scored: answerable.length,
      queries_total: rows.length,
      rank_lists: rows.map((row) => ({ id: row.id, ranked: row.ranked })),
    });
    console.log(
      `${config.id.padEnd(22)} R@1=${(summary.recall_at_1 * 100).toFixed(1)}%  ` +
        `R@4=${(summary.recall_at_4 * 100).toFixed(1)}%  R@8=${(summary.recall_at_8 * 100).toFixed(1)}%  ` +
        `MRR=${summary.mrr_at_8.toFixed(4)}  nDCG@5=${summary.ndcg_at_5.toFixed(4)}  ` +
        `nDCG@10=${summary.ndcg_at_10.toFixed(4)}  p50=${summary.latency_ms.p50.toFixed(1)}ms  p95=${summary.latency_ms.p95.toFixed(1)}ms`,
    );
  }

  // --- paired comparison against Pi's BM25 -------------------------------
  const baselineRows = allRows["bm25_pi"];
  const paired: Record<string, ReturnType<typeof pairedReport>> = {};
  if (baselineRows) {
    for (const [id, rows] of Object.entries(allRows)) {
      if (id === "bm25_pi") continue;
      paired[id] = pairedReport(rows, baselineRows);
    }
  }
  for (const [id, report] of Object.entries(paired)) {
    const pp = (value: number) => `${value >= 0 ? "+" : ""}${(value * 100).toFixed(2)}pp`;
    console.log(
      `vs bm25_pi ${id.padEnd(22)} R@1 ${pp(report.recall_at_1.delta)} ` +
        `[${pp(report.recall_at_1.ci95[0])}, ${pp(report.recall_at_1.ci95[1])}]  ` +
        `R@4 ${pp(report.recall_at_4.delta)} [${pp(report.recall_at_4.ci95[0])}, ${pp(report.recall_at_4.ci95[1])}]  ` +
        `R@8 ${pp(report.recall_at_8.delta)} [${pp(report.recall_at_8.ci95[0])}, ${pp(report.recall_at_8.ci95[1])}]`,
    );
  }

  // --- RRF vs the shipped weighted sum, head to head ---------------------
  // Same candidate lists, same documents, only the fusion rule differs.
  const weightedRows = allRows["zvec_hybrid"];
  const rrfRows = allRows["zvec_rrf"];
  const pairedVsWeighted = rrfRows && weightedRows ? pairedReport(rrfRows, weightedRows) : null;
  if (pairedVsWeighted) {
    const pp = (value: number) => `${value >= 0 ? "+" : ""}${(value * 100).toFixed(2)}pp`;
    console.log(
      `vs zvec_hybrid zvec_rrf          R@1 ${pp(pairedVsWeighted.recall_at_1.delta)} ` +
        `[${pp(pairedVsWeighted.recall_at_1.ci95[0])}, ${pp(pairedVsWeighted.recall_at_1.ci95[1])}]  ` +
        `R@4 ${pp(pairedVsWeighted.recall_at_4.delta)}  R@8 ${pp(pairedVsWeighted.recall_at_8.delta)}  ` +
        `R@8 W/L/T ${pairedVsWeighted.recall_at_8.wins}/${pairedVsWeighted.recall_at_8.losses}/${pairedVsWeighted.recall_at_8.ties}`,
    );
  }

  // --- fusion weight, chosen on a dev split, reported on the held-out rest --
  // `BENCH_SWEEPS=0` skips these two passes: each opens another full index and
  // re-ranks every query, which is affordable at 1k tools and wasteful at 16k.
  const devSize = queries.filter((item) => fnv(item.id) % 2 === 0).length;
  let fusionSweep: Record<string, unknown> | null = null;
  let rrfSweep: Record<string, unknown> | null = null;
  if (process.env.BENCH_SWEEPS !== "0") {
    const WEIGHTS = [0.25, 0.4, 0.5, 0.6, 0.75];
    const sweepIndex = await openIndex("pi");
    await sweepIndex.searchWith(queries[0].query, OVERFETCH, {
      denseWeight: 0.5,
      lexicalWeight: 0.5,
    });
    const sweep = [];
    for (const weight of WEIGHTS) {
      const rows: Row[] = [];
      for (const item of queries) {
        const ranked = (
          await sweepIndex.searchWith(item.query, OVERFETCH, {
            denseWeight: weight,
            lexicalWeight: 1 - weight,
          })
        )
          .slice(0, FINAL_K)
          .map((hit) => hit.name);
        rows.push({ id: item.id, category: item.category, expected: item.expected, ranked, ms: 0 });
      }
      sweep.push({
        dense_weight: weight,
        sparse_weight: Number((1 - weight).toFixed(2)),
        dev: summarize(rows.filter((row) => fnv(row.id) % 2 === 0)),
        test: summarize(rows.filter((row) => fnv(row.id) % 2 === 1)),
      });
    }
    sweepIndex.close();
    const best = sweep.reduce((winner, entry) =>
      entry.dev.mrr_at_8 > winner.dev.mrr_at_8 ? entry : winner,
    );
    fusionSweep = {
      dev_queries: devSize,
      test_queries: queries.length - devSize,
      selection_metric: "dev MRR@8",
      selected_dense_weight: best.dense_weight,
      entries: sweep,
    };
    console.log(
      `\nfusion sweep: best dev dense_weight=${best.dense_weight} ` +
        `(dev MRR ${best.dev.mrr_at_8.toFixed(4)}, held-out MRR ${best.test.mrr_at_8.toFixed(4)}, R@8 ${(best.test.recall_at_8 * 100).toFixed(1)}%)`,
    );
  }

  // --- RRF's damping constant, same dev/held-out protocol -----------------
  if (process.env.BENCH_SWEEPS !== "0") {
    const RRF_KS = [10, 30, 60, 100];
    const rrfIndex = await openIndex("pi");
    await rrfIndex.searchWith(queries[0].query, OVERFETCH, { fusion: "rrf" });
    const entries = [];
    for (const rrfK of RRF_KS) {
      const rows: Row[] = [];
      for (const item of queries) {
        const ranked = (await rrfIndex.searchWith(item.query, OVERFETCH, { fusion: "rrf", rrfK }))
          .slice(0, FINAL_K)
          .map((hit) => hit.name);
        rows.push({ id: item.id, category: item.category, expected: item.expected, ranked, ms: 0 });
      }
      entries.push({
        rrf_k: rrfK,
        dev: summarize(rows.filter((row) => fnv(row.id) % 2 === 0)),
        test: summarize(rows.filter((row) => fnv(row.id) % 2 === 1)),
      });
    }
    rrfIndex.close();
    const bestRrf = entries.reduce((winner, entry) =>
      entry.dev.mrr_at_8 > winner.dev.mrr_at_8 ? entry : winner,
    );
    rrfSweep = {
      dev_queries: devSize,
      test_queries: queries.length - devSize,
      selection_metric: "dev MRR@8",
      selected_k: bestRrf.rrf_k,
      entries,
    };
    console.log(
      `rrf sweep: best dev k=${bestRrf.rrf_k} ` +
        `(dev MRR ${bestRrf.dev.mrr_at_8.toFixed(4)}, held-out MRR ${bestRrf.test.mrr_at_8.toFixed(4)}, R@8 ${(bestRrf.test.recall_at_8 * 100).toFixed(1)}%)`,
    );
  }

  // --- persist ------------------------------------------------------------
  mkdirSync(OUT_DIR, { recursive: true });
  const byCategoryCounts: Record<string, number> = {};
  for (const item of queries)
    byCategoryCounts[item.category] = (byCategoryCounts[item.category] ?? 0) + 1;

  const payload = {
    meta: {
      generated_at: new Date().toISOString(),
      node: process.version,
      corpus_tools: corpus.length,
      queries: { total: queries.length, by_category: byCategoryCounts },
      final_k: FINAL_K,
      overfetch: OVERFETCH,
      embed_model: currentModelId(),
      embed_models: { local: currentModelId(), bailian: BAILIAN_MODEL },
      bailian_usage:
        bailianStats.requests > 0
          ? { ...bailianStats, embed_dim: Number(process.env.BAILIAN_EMBED_DIM ?? 1024) }
          : null,
      pi_tool_js: PI_TOOL_JS,
      pi_bm25: "imported",
      document_diff: documentDiff,
      index: indexBuild,
    },
    paired_vs_pi_bm25: paired,
    paired_rrf_vs_weighted: pairedVsWeighted,
    fusion_weight_sweep: fusionSweep,
    rrf_k_sweep: rrfSweep,
    configs: results,
  };
  writeFileSync(OUT_PATH, JSON.stringify(payload, null, 2));
  console.log(`\nwrote ${OUT_PATH}`);
}

main().then(
  () => process.exit(0),
  (error) => {
    console.error(error);
    process.exit(1);
  },
);
