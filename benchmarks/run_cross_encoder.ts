/**
 * Second-stage rerank experiment: does a cross-encoder move R@1?
 *
 * The e2e run says the loss is positional, not a matter of coverage: on the
 * 1,648 questions whose gold *was* loaded, the model picked it 94.5% of the time
 * at position 0 and 61.8% at position 1. So the question this script answers is
 * narrow: take the shipped fused order, reorder its first 8-64 candidates with a
 * cross-encoder, and count how often the gold lands first.
 *
 * What is measured, per query, in one pass:
 *   - the fused pool (default 64, the pool the extension ships with),
 *   - cross-encoder scores for that whole pool, once,
 *   - for each depth d, the top 8 of `pool[0:d]` re-sorted by those scores.
 * Depth reuses one scoring pass because pair scores do not depend on the
 * prefix, which is also why a sweep costs the same as the widest depth.
 *
 * Fairness: same corpus, same shipped documents (`buildDocument` + the
 * property-name view), same fused weights as the extension's local backend.
 * The baseline row is this process's own fused@8, not a number copied from
 * `retrieval_results.json` — a reranker compared against a stale baseline
 * proves nothing.
 *
 * Run:
 *   npx tsx benchmarks/run_cross_encoder.ts
 *   BENCH_LIMIT=100 npx tsx benchmarks/run_cross_encoder.ts      # smoke
 *   RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2 npx tsx benchmarks/run_cross_encoder.ts
 *
 * Writes `benchmarks/results/rerank_cx_results.json` (override: BENCH_OUT).
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { buildDocument, buildNameDocument, type ToolDocumentSource } from "../src/document.ts";
import { ZvecToolIndex } from "../src/zvec-index.ts";
import { CrossEncoder } from "./cross-encoder.ts";

const HERE = join(fileURLToPath(import.meta.url), "..");
const DATA_DIR = process.env.BENCH_DATA_DIR ? resolve(process.env.BENCH_DATA_DIR) : HERE;
const CORPUS_PATH = join(DATA_DIR, "corpus.json");
const QUERIES_PATH = join(DATA_DIR, "queries.json");
const STORE_DIR = process.env.BENCH_STORE_DIR
  ? resolve(process.env.BENCH_STORE_DIR)
  : join(HERE, ".zvec-index");
const OUT_PATH = join(HERE, "results", process.env.BENCH_OUT ?? "rerank_cx_results.json");

/** How many tools one `tool_search` call loads (Pi's default). */
const FINAL_K = 8;
/** The shipped candidate pool (`CANDIDATE_POOL` in `src/index.ts`). */
const POOL = Number(process.env.RERANK_POOL ?? 64);
/** Depths to sweep; each is "top-8 of the first d candidates, re-sorted". */
const DEPTHS = (process.env.RERANK_DEPTHS ?? "8,16,24,32,64")
  .split(",")
  .map((value) => Number(value.trim()))
  .filter((value) => Number.isFinite(value) && value >= FINAL_K && value <= POOL);
/**
 * Blend weights for `score = a*ce + (1-a)*fused_rank`.
 *
 * Pure reranking loses on this corpus for a specific reason: a tenth of the
 * tools are near-duplicates of each other (`calculate_triangle_area` vs
 * `calc_area_triangle`), the cross-encoder reads them as equally relevant and
 * flips a coin, while the fused ranker separates them by exact name tokens. A
 * blend keeps that tie-break and only lets the cross-encoder overrule the head
 * when it is confident. Empty disables the sweep.
 */
const BLEND_ALPHAS = (process.env.RERANK_ALPHAS ?? "0.25,0.5,0.75")
  .split(",")
  .map((value) => Number(value.trim()))
  .filter((value) => Number.isFinite(value) && value > 0 && value <= 1);
/** Which depth the blend sweep re-sorts. */
const BLEND_DEPTH = Number(process.env.RERANK_BLEND_DEPTH ?? 24);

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
  /** BFCL live sets restrict which tools are legal for the question. */
  catalog?: string[];
}

interface Row {
  id: string;
  category: string;
  expected: string[];
  ranked: string[];
  /** Total wall time for this row (fuse + rerank). */
  ms: number;
  /** Dense/lexical fusion only. */
  fuseMs: number;
  /** Cross-encoder over the full pool; 0 for the baseline row. */
  rerankMs: number;
}

// --------------------------------------------------------------------------
// Metrics (same arithmetic as `run_retrieval.ts`, kept local so this script
// does not import a module whose top level resolves the installed Pi).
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

function bootstrapCi(values: readonly number[], seed = 20261023): [number, number] {
  if (values.length === 0) return [0, 0];
  const random = mulberry32(seed);
  const means: number[] = [];
  for (let iteration = 0; iteration < 2000; iteration++) {
    let total = 0;
    for (let i = 0; i < values.length; i++) total += values[Math.floor(random() * values.length)];
    means.push(total / values.length);
  }
  means.sort((a, b) => a - b);
  return [percentile(means, 0.025), percentile(means, 0.975)];
}

function firstHitRank(row: Row, k: number): number {
  const window = row.ranked.slice(0, k);
  for (let i = 0; i < window.length; i++) {
    if (row.expected.includes(window[i])) return i + 1;
  }
  return 0;
}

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
  const mean = (values: readonly number[]) =>
    values.length === 0 ? 0 : values.reduce((sum, value) => sum + value, 0) / values.length;
  const at1 = rows.map((row) => (firstHitRank(row, 1) > 0 ? 1 : 0));
  const at4 = rows.map((row) => (firstHitRank(row, 4) > 0 ? 1 : 0));
  const at8 = rows.map((row) => (firstHitRank(row, 8) > 0 ? 1 : 0));
  const reciprocal = rows.map((row) => {
    const rank = firstHitRank(row, FINAL_K);
    return rank > 0 ? 1 / rank : 0;
  });
  const fuse = [...rows.map((row) => row.fuseMs)].sort((a, b) => a - b);
  const rerank = rows
    .filter((row) => row.rerankMs > 0)
    .map((row) => row.rerankMs)
    .sort((a, b) => a - b);
  return {
    recall_at_1: mean(at1),
    recall_at_4: mean(at4),
    recall_at_8: mean(at8),
    mrr_at_8: mean(reciprocal),
    ndcg_at_5: mean(rows.map((row) => ndcgAt(row, 5))),
    latency_ms: {
      fuse_p50: percentile(fuse, 0.5),
      fuse_p95: percentile(fuse, 0.95),
      rerank_p50: percentile(rerank, 0.5),
      rerank_p95: percentile(rerank, 0.95),
    },
    ci95: {
      recall_at_1: bootstrapCi(at1),
      recall_at_4: bootstrapCi(at4),
      recall_at_8: bootstrapCi(at8),
    },
  };
}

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
    ci95: [percentile(means, 0.025), percentile(means, 0.975)] as [number, number],
    wins: diffs.filter((value) => value > 1e-9).length,
    losses: diffs.filter((value) => value < -1e-9).length,
    ties: diffs.filter((value) => Math.abs(value) <= 1e-9).length,
  };
}

const pct = (value: number) => `${(value * 100).toFixed(1)}%`;
const pp = (value: number) => `${value >= 0 ? "+" : ""}${(value * 100).toFixed(1)}pp`;

/** Name tokens, for spotting the near-duplicate twins this corpus is full of. */
function nameTokens(id: string): Set<string> {
  return new Set(id.split(/[^a-z0-9]+/i).filter(Boolean));
}

function lookalike(a: string, b: string): boolean {
  if (a === b) return true;
  const left = nameTokens(a);
  const right = nameTokens(b);
  let shared = 0;
  for (const token of left) if (right.has(token)) shared++;
  const union = left.size + right.size - shared;
  return union > 0 && shared / union >= 0.5;
}

/** Min-max over a prefix; a flat vector keeps its order by scoring 0.5. */
function minmax(values: readonly number[]): number[] {
  let lo = Number.POSITIVE_INFINITY;
  let hi = Number.NEGATIVE_INFINITY;
  for (const value of values) {
    if (value < lo) lo = value;
    if (value > hi) hi = value;
  }
  if (hi - lo < 1e-9) return values.map(() => 0.5);
  return values.map((value) => (value - lo) / (hi - lo));
}

/** How the document text handed to the cross-encoder is built. */
type DocMode = "full" | "name-description";

async function main() {
  if (!existsSync(CORPUS_PATH) || !existsSync(QUERIES_PATH)) {
    throw new Error("run export_dataset.py first: corpus.json / queries.json are missing");
  }
  const corpus = JSON.parse(readFileSync(CORPUS_PATH, "utf8")) as CorpusTool[];
  const queries = JSON.parse(readFileSync(QUERIES_PATH, "utf8")) as QueryItem[];
  const queryLimit = Number(process.env.BENCH_LIMIT ?? 0);
  if (Number.isFinite(queryLimit) && queryLimit > 0) queries.splice(queryLimit);
  if (queries.length === 0) throw new Error(`no queries in ${QUERIES_PATH}`);

  const docMode = (process.env.RERANK_DOC ?? "full") as DocMode;
  const docText = new Map<string, string>();
  for (const tool of corpus) {
    docText.set(
      tool.id,
      docMode === "name-description"
        ? `${tool.name} ${tool.name.replaceAll("_", " ")} ${tool.description ?? ""}`
        : buildDocument(tool),
    );
  }

  // The shipped shape: full document for both channels, plus the property-name
  // view. Same text the extension indexes, so the baseline row is the shipped
  // ranker and not an approximation of it.
  const documents = corpus.map((tool) => ({
    id: tool.id,
    text: buildDocument(tool),
    names: buildNameDocument(tool),
  }));

  mkdirSync(STORE_DIR, { recursive: true });
  mkdirSync(join(HERE, "results"), { recursive: true });
  const index = await ZvecToolIndex.openOrBuild(
    documents,
    join(STORE_DIR, "pi-v3-text"),
    join(STORE_DIR, "pi-v3-text.meta.json"),
  );
  if (index.isFallback) throw new Error("zvec index unavailable; refusing to rank a BM25 fallback");
  console.log(
    `index: ${index.origin} in ${index.buildMs}ms, weights ${JSON.stringify(index.weights)}`,
  );

  const cx = await CrossEncoder.load();
  console.log(
    `reranker: ${cx.id} (${cx.dtype}, batch ${cx.batch}, max ${cx.maxLength} tokens) loaded in ${cx.loadMs}ms`,
  );

  // One pass per query; every depth is read off the same score vector.
  const depths = [...new Set(DEPTHS)].sort((a, b) => a - b);
  const configIds = [
    "fused",
    ...depths.map((depth) => `cx@${depth}`),
    ...BLEND_ALPHAS.map((alpha) => `blend@${BLEND_DEPTH}@${alpha}`),
  ];
  const rowsByConfig = new Map<string, Row[]>(configIds.map((id) => [id, []]));
  // Where the first gold sat in the fused pool: the pool's own ceiling, and the
  // number the e2e analysis reports as "loaded but not first".
  const poolRanks: number[] = [];
  // Diagnostics: a reranker that disagrees with the head of the fused list on
  // most queries is not "reordering", it is the other system — and the size of
  // that disagreement says which one the pool was already trusting.
  let top1Agreements = 0;
  const flips: string[] = [];
  // Split the disagreements by cause: a twin pick is the cross-encoder being
  // unable to tell duplicates apart, anything else is a real reordering.
  let flipLookalike = 0;
  let flipOther = 0;

  // Warm the path: model load is reported separately, the first forward pass is not.
  await cx.score(queries[0].query, [docText.get(queries[0].expected[0]) ?? "warm up"]);
  const started = Date.now();

  for (let i = 0; i < queries.length; i++) {
    const item = queries[i];
    const fuseStart = performance.now();
    const fused = await index.search(item.query, POOL);
    const fuseMs = performance.now() - fuseStart;
    const ids = fused.map((hit) => hit.name);

    // Gold's position in the pool, for the ceiling column. `expected` holds
    // sanitized names, which is what the index keys on.
    const goldPoolRank = ids.findIndex((id) => item.expected.includes(id));
    poolRanks.push(goldPoolRank);

    const rerankStart = performance.now();
    const scores = await cx.score(
      item.query,
      ids.map((id) => docText.get(id) ?? ""),
    );
    const rerankMs = performance.now() - rerankStart;

    // Full-pool CE order, used for diagnostics only; each depth re-sorts its
    // own prefix below.
    const ceOrder = ids
      .map((id, offset) => ({ id, score: scores[offset] }))
      .sort((a, b) => b.score - a.score);
    if (ceOrder[0].id === ids[0]) top1Agreements++;
    if (goldPoolRank === 0 && ceOrder[0].id !== ids[0]) {
      if (lookalike(ceOrder[0].id, ids[0])) flipLookalike++;
      else flipOther++;
    }
    if (
      process.env.RERANK_DEBUG === "1" &&
      goldPoolRank === 0 &&
      ceOrder[0].id !== ids[0] &&
      flips.length < 5
    ) {
      const ceRank = ceOrder.findIndex((hit) => hit.id === ids[0]) + 1;
      flips.push(
        `  gold ${ids[0]} fused#1 -> ce#${ceRank} ` +
          `(fused score ${fused[0].score.toFixed(3)}, ce chose ${ceOrder[0].id} ` +
          `@${ceOrder[0].score.toFixed(3)} vs ${scores[0].toFixed(3)})\n` +
          `    query: ${item.query}`,
      );
    }

    const catalog = item.catalog;
    const expected = catalog ? item.expected.filter((id) => catalog.includes(id)) : item.expected;
    const legal = (ranked: string[]) =>
      catalog ? ranked.filter((id) => catalog.includes(id)) : ranked;

    rowsByConfig.get("fused")!.push({
      id: item.id,
      category: item.category,
      expected,
      ranked: legal(ids.slice(0, FINAL_K)),
      ms: fuseMs,
      fuseMs,
      rerankMs: 0,
    });

    for (const depth of depths) {
      const prefix = ids.slice(0, depth);
      const order = prefix
        .map((id, offset) => ({ id, score: scores[offset] }))
        .sort((a, b) => b.score - a.score)
        .map((hit) => hit.id);
      rowsByConfig.get(`cx@${depth}`)!.push({
        id: item.id,
        category: item.category,
        expected,
        ranked: legal(order.slice(0, FINAL_K)),
        ms: fuseMs + rerankMs,
        fuseMs,
        rerankMs,
      });
    }

    // Blends: CE score mixed with the fused rank (1 for the fused top-1, 0 for
    // the bottom of the prefix), so the exact-name tie-break survives and the
    // cross-encoder only moves things it is sure about.
    if (BLEND_ALPHAS.length > 0) {
      const prefix = ids.slice(0, BLEND_DEPTH);
      const ceNorm = minmax(scores.slice(0, BLEND_DEPTH));
      const span = Math.max(1, prefix.length - 1);
      for (const alpha of BLEND_ALPHAS) {
        const order = prefix
          .map((id, offset) => ({
            id,
            score: alpha * ceNorm[offset] + (1 - alpha) * (1 - offset / span),
          }))
          .sort((a, b) => b.score - a.score)
          .map((hit) => hit.id);
        rowsByConfig.get(`blend@${BLEND_DEPTH}@${alpha}`)!.push({
          id: item.id,
          category: item.category,
          expected,
          ranked: legal(order.slice(0, FINAL_K)),
          ms: fuseMs + rerankMs,
          fuseMs,
          rerankMs,
        });
      }
    }

    if ((i + 1) % 100 === 0 || i + 1 === queries.length) {
      const elapsed = (Date.now() - started) / 1000;
      const rate = (i + 1) / elapsed;
      const eta = (queries.length - i - 1) / rate;
      console.log(
        `  ${i + 1}/${queries.length}  ${elapsed.toFixed(0)}s elapsed, ` +
          `~${eta.toFixed(0)}s left (${rate.toFixed(1)} q/s)`,
      );
    }
  }
  index.close();

  // Scored rows: a question with no right tool cannot be scored by recall.
  const answerableByConfig = new Map<string, Row[]>();
  for (const [id, rows] of rowsByConfig) {
    answerableByConfig.set(
      id,
      rows.filter((row) => row.expected.length > 0),
    );
  }
  const baseline = answerableByConfig.get("fused")!;

  const poolHit = poolRanks.filter((rank) => rank >= 0).length / poolRanks.length;
  const poolFirst = poolRanks.filter((rank) => rank === 0).length / poolRanks.length;
  const agreement = top1Agreements / queries.length;
  console.log(
    `\npool@${POOL}: gold present ${pct(poolHit)}, gold already first ${pct(poolFirst)}; ` +
      `cross-encoder keeps the fused top-1 on ${pct(agreement)} of queries`,
  );
  if (flips.length > 0) console.log(`\nflipped queries:\n${flips.join("\n")}`);
  console.log(
    `top-1 flips where the fused head was gold: ${flipLookalike} to a lookalike name, ` +
      `${flipOther} to something else`,
  );

  const configs = configIds.map((id) => {
    const rows = answerableByConfig.get(id)!;
    const summary = summarize(rows);
    const categories = [...new Set(rows.map((row) => row.category))].sort();
    const byCategory = Object.fromEntries(
      categories.map((category) => [
        category,
        summarize(rows.filter((row) => row.category === category)),
      ]),
    );
    return {
      id,
      summary,
      by_category: byCategory,
      paired_vs_fused:
        id === "fused"
          ? null
          : {
              recall_at_1: pairedDelta(rows, baseline, (row) => (firstHitRank(row, 1) > 0 ? 1 : 0)),
              recall_at_8: pairedDelta(rows, baseline, (row) => (firstHitRank(row, 8) > 0 ? 1 : 0)),
              mrr_at_8: pairedDelta(rows, baseline, (row) => {
                const rank = firstHitRank(row, FINAL_K);
                return rank > 0 ? 1 / rank : 0;
              }),
            },
    };
  });

  console.log(
    `\n${"config".padEnd(18)} ${"R@1".padStart(7)} ${"R@4".padStart(7)} ${"R@8".padStart(7)} ` +
      `${"MRR".padStart(7)} ${"nDCG@5".padStart(7)}  ${"dR@1 [95% CI]".padEnd(24)} W/L/T   ` +
      `fuse p50   rerank p50`,
  );
  for (const config of configs) {
    const { summary } = config;
    const delta = config.paired_vs_fused?.recall_at_1;
    const deltaText = delta
      ? `${pp(delta.delta)} [${pp(delta.ci95[0])}, ${pp(delta.ci95[1])}]`
      : "—";
    const wlt = delta ? `${delta.wins}/${delta.losses}/${delta.ties}` : "—";
    console.log(
      `${config.id.padEnd(18)} ${pct(summary.recall_at_1).padStart(7)} ` +
        `${pct(summary.recall_at_4).padStart(7)} ${pct(summary.recall_at_8).padStart(7)} ` +
        `${summary.mrr_at_8.toFixed(4).padStart(7)} ${summary.ndcg_at_5.toFixed(4).padStart(7)}  ` +
        `${deltaText.padEnd(24)} ${wlt.padEnd(7)} ` +
        `${summary.latency_ms.fuse_p50.toFixed(1).padStart(7)}ms ` +
        `${summary.latency_ms.rerank_p50.toFixed(0).padStart(8)}ms`,
    );
  }

  const payload = {
    meta: {
      generated_at: new Date().toISOString(),
      rerank_model: cx.id,
      rerank_dtype: cx.dtype,
      rerank_batch: cx.batch,
      rerank_max_len: cx.maxLength,
      rerank_load_ms: cx.loadMs,
      doc_mode: docMode,
      pool: POOL,
      depths,
      final_k: FINAL_K,
      queries: queries.length,
      // What the whole exercise is for: the pool's own ceiling.
      gold_in_pool: poolHit,
      gold_first_in_pool: poolFirst,
      ce_top1_agreement: agreement,
      ce_flip_lookalike: flipLookalike,
      ce_flip_other: flipOther,
      blend_alphas: BLEND_ALPHAS,
      blend_depth: BLEND_DEPTH,
      index_origin: index.origin,
      index_build_ms: index.buildMs,
      weights: index.weights,
      latency_note: "rerank_p50 covers the full pool; a depth-d install pays roughly d/pool of it",
    },
    configs,
    rows: Object.fromEntries(answerableByConfig),
  };

  writeFileSync(OUT_PATH, `${JSON.stringify(payload, null, 2)}\n`);
  console.log(`\nwrote ${OUT_PATH}`);
}

await main();
