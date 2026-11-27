/**
 * Where does the last 10% of R@8 go? Candidate generation, or ranking?
 *
 * `run_retrieval.ts` showed the candidate pool is the biggest single lever
 * (R@8 88.8 → 90.5 moving it from 16 to 128), and `run_channels.ts` showed a
 * second FTS tokenizer and a name-only store add nothing on top. That leaves two
 * explanations for the queries that still miss:
 *
 *   (a) the right tool is not in either channel's 128-candidate list, or
 *   (b) it is there, but the fusion ranks it below 8.
 *
 * This probe answers that directly (the "oracle" rows) and then tests the one
 * cheap reranker that is not already part of the fusion: lexical *coverage* of
 * the query by the candidate document. Coverage is not a BM25 score — it does
 * not care how often or how rare a term is, only whether all of the query's
 * content words are represented — so it complements BM25 instead of repeating
 * it, and it costs a Set lookup per candidate.
 *
 * Run: npx tsx benchmarks/run_rerank.ts
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { buildDocument, type ToolDocumentSource } from "../src/document.ts";
import { normalizeScores, type SearchHit } from "../src/fusion.ts";
import { ZvecToolIndex } from "../src/zvec-index.ts";

const HERE = join(fileURLToPath(import.meta.url), "..");
const CORPUS_PATH = join(HERE, "corpus.json");
const QUERIES_PATH = join(HERE, "queries.json");
const STORE_DIR = join(HERE, ".zvec-index");
const OUT_PATH = join(HERE, "results", "rerank_results.json");

const FINAL_K = 8;
/** Wide enough that the oracle rows mean something. */
const POOL = 128;
/** How many fused candidates the rerank stage is allowed to see. */
const RERANK_DEPTH = 64;

interface CorpusTool extends ToolDocumentSource {
  id: string;
  name: string;
  description: string;
  parameters?: unknown;
}

interface QueryItem {
  id: string;
  category: string;
  query: string;
  expected: string[];
}

interface Row {
  id: string;
  category: string;
  expected: string[];
  ranked: string[];
  ms: number;
}

const STOP_WORDS = new Set([
  "a",
  "an",
  "and",
  "are",
  "as",
  "at",
  "be",
  "by",
  "can",
  "do",
  "for",
  "from",
  "get",
  "i",
  "in",
  "is",
  "it",
  "me",
  "my",
  "of",
  "on",
  "or",
  "please",
  "the",
  "this",
  "to",
  "what",
  "with",
  "you",
]);

/**
 * Same split Pi's BM25 uses for identifiers (camelCase and snake_case both
 * become separate terms), plus a light stemmer, so `emails` covers `email`.
 */
function coverageTerms(text: string): string[] {
  return text
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2")
    .toLowerCase()
    .split(/[^a-z0-9\u4e00-\u9fff]+/)
    .filter((term) => term.length > 1 && !STOP_WORDS.has(term))
    .map((term) =>
      term.length > 3 && term.endsWith("s") && !term.endsWith("ss") ? term.slice(0, -1) : term,
    );
}

function percentile(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return 0;
  const position = (sorted.length - 1) * q;
  const low = Math.floor(position);
  const high = Math.ceil(position);
  if (low === high) return sorted[low];
  return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
}

function firstHitRank(row: Row, k: number): number {
  const window = row.ranked.slice(0, k);
  for (let i = 0; i < window.length; i++) {
    if (row.expected.includes(window[i])) return i + 1;
  }
  return 0;
}

function summarize(rows: readonly Row[]) {
  const mean = (values: readonly number[]) =>
    values.length === 0 ? 0 : values.reduce((sum, value) => sum + value, 0) / values.length;
  const latencies = rows.map((row) => row.ms).sort((a, b) => a - b);
  return {
    recall_at_1: mean(rows.map((row) => (firstHitRank(row, 1) > 0 ? 1 : 0))),
    recall_at_4: mean(rows.map((row) => (firstHitRank(row, 4) > 0 ? 1 : 0))),
    recall_at_8: mean(rows.map((row) => (firstHitRank(row, 8) > 0 ? 1 : 0))),
    mrr_at_8: mean(
      rows.map((row) => {
        const rank = firstHitRank(row, FINAL_K);
        return rank > 0 ? 1 / rank : 0;
      }),
    ),
    latency_ms: { p50: percentile(latencies, 0.5), p95: percentile(latencies, 0.95) },
  };
}

interface Candidate {
  id: string;
  fused: number;
  coverage: number;
  rankScore: number;
}

/**
 * Fuse two lists (min-max each), then optionally re-score the top
 * `RERANK_DEPTH` by `fused + coverageWeight * coverage`.
 */
function rankFused(
  dense: readonly SearchHit[],
  lexical: readonly SearchHit[],
  coverage: ReadonlyMap<string, number>,
  k: number,
  coverageWeight: number,
): string[] {
  const denseScores = normalizeScores(dense);
  const lexicalScores = normalizeScores(lexical);
  const candidates: Candidate[] = [];
  for (const id of new Set([...denseScores.keys(), ...lexicalScores.keys()])) {
    candidates.push({
      id,
      fused: 0.5 * (denseScores.get(id) ?? 0) + 0.5 * (lexicalScores.get(id) ?? 0),
      coverage: coverage.get(id) ?? 0,
      rankScore: 0,
    });
  }
  candidates.sort((a, b) => b.fused - a.fused);
  const window = candidates.slice(0, RERANK_DEPTH);
  for (const candidate of window) {
    candidate.rankScore = candidate.fused + coverageWeight * candidate.coverage;
  }
  if (coverageWeight > 0) window.sort((a, b) => b.rankScore - a.rankScore);
  return window.slice(0, k).map((candidate) => candidate.id);
}

async function main() {
  if (!existsSync(CORPUS_PATH) || !existsSync(QUERIES_PATH)) {
    throw new Error("run export_dataset.py first: corpus.json / queries.json are missing");
  }
  const corpus = JSON.parse(readFileSync(CORPUS_PATH, "utf8")) as CorpusTool[];
  const queries = JSON.parse(readFileSync(QUERIES_PATH, "utf8")) as QueryItem[];
  const documents = corpus.map((tool) => ({ id: tool.id, text: buildDocument(tool) }));

  const index = await ZvecToolIndex.openOrBuild(
    documents,
    join(STORE_DIR, "pi-text"),
    join(STORE_DIR, "pi-text.meta.json"),
  );
  if (index.isFallback) throw new Error("zvec unavailable, refusing to report");

  // --- per-query candidate sets, once -------------------------------------
  interface Prepared {
    query: QueryItem;
    dense: SearchHit[];
    lexical: SearchHit[];
    coverage: Map<string, number>;
  }
  const prepared: Prepared[] = [];
  for (const query of queries) {
    const [dense, lexical] = await Promise.all([
      index.searchDense(query.query, POOL),
      index.searchLexical(query.query, POOL),
    ]);
    const queryTerms = [...new Set(coverageTerms(query.query))];
    const coverage = new Map<string, number>();
    for (const document of documents) {
      if (queryTerms.length === 0) continue;
      const documentTerms = new Set(coverageTerms(document.text));
      let hit = 0;
      for (const term of queryTerms) {
        if (documentTerms.has(term)) hit++;
        // Chinese queries: fall back to substring presence for terms the
        // tokenizer cannot split (no segmentation here, by design).
        else if (/[\u4e00-\u9fff]/.test(term) && document.text.includes(term)) hit++;
      }
      if (hit > 0) coverage.set(document.id, hit / queryTerms.length);
    }
    prepared.push({ query, dense, lexical, coverage });
  }

  // --- oracle: is the answer even in the pool? -----------------------------
  let unionHit = 0;
  let denseOnly = 0;
  let lexicalOnly = 0;
  let eitherAt8 = 0;
  for (const { query, dense, lexical } of prepared) {
    const denseIds = new Set(dense.map((hit) => hit.id));
    const lexicalIds = new Set(lexical.map((hit) => hit.id));
    const expected = new Set(query.expected);
    const inDense = [...denseIds].some((id) => expected.has(id));
    const inLexical = [...lexicalIds].some((id) => expected.has(id));
    if (inDense || inLexical) unionHit++;
    if (inDense) denseOnly++;
    if (inLexical) lexicalOnly++;
    const fusedIds = rankFused(dense, lexical, new Map(), FINAL_K, 0);
    if (fusedIds.some((id) => expected.has(id))) eitherAt8++;
  }
  const total = prepared.length;
  console.log(
    `candidate ceiling (either channel's top ${POOL}): ${((unionHit / total) * 100).toFixed(1)}%  ` +
      `(dense ${((denseOnly / total) * 100).toFixed(1)}%, FTS ${((lexicalOnly / total) * 100).toFixed(1)}%)`,
  );
  console.log(
    `fused R@8 inside that pool: ${((eitherAt8 / total) * 100).toFixed(1)}%  ` +
      `→ ranking loses ${(((unionHit - eitherAt8) / total) * 100).toFixed(1)}pp`,
  );

  // --- coverage rerank sweep ----------------------------------------------
  const results: Array<{ weight: number; summary: ReturnType<typeof summarize> }> = [];
  for (const weight of [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]) {
    const rows: Row[] = [];
    for (const { query, dense, lexical, coverage } of prepared) {
      const started = process.hrtime.bigint();
      const ranked = rankFused(dense, lexical, coverage, FINAL_K, weight);
      const ms = Number(process.hrtime.bigint() - started) / 1e6;
      rows.push({ id: query.id, category: query.category, expected: query.expected, ranked, ms });
    }
    const summary = summarize(rows);
    results.push({ weight, summary });
    console.log(
      `coverage +${weight.toFixed(2)}      R@1=${(summary.recall_at_1 * 100).toFixed(1)}%  ` +
        `R@4=${(summary.recall_at_4 * 100).toFixed(1)}%  R@8=${(summary.recall_at_8 * 100).toFixed(1)}%  ` +
        `MRR=${summary.mrr_at_8.toFixed(4)}  rerank p50=${summary.latency_ms.p50.toFixed(2)}ms`,
    );
  }

  writeFileSync(
    OUT_PATH,
    JSON.stringify(
      {
        meta: {
          generated_at: new Date().toISOString(),
          final_k: FINAL_K,
          pool: POOL,
          rerank_depth: RERANK_DEPTH,
          candidate_ceiling: unionHit / total,
          fused_recall_at_8: eitherAt8 / total,
        },
        coverage_sweep: results,
      },
      null,
      2,
    ),
  );
  console.log(`\nwrote ${OUT_PATH}`);
  index.close();
}

await main();
