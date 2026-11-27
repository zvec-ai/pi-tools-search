/**
 * Does the *document view* matter more than the fusion?
 *
 * The measure above is unambiguous: with a 128-candidate pool the right tool is
 * present 98.3% of the time, but the fused ranking only puts it in the top 8
 * 90.5% of the time. The fusion knobs (`run_retrieval.ts`), a second FTS
 * tokenizer and a name-only store (`run_channels.ts`), and lexical coverage
 * (`run_rerank.ts`) all failed to close that gap, so the loss is in the
 * *similarity*, not in the arithmetic.
 *
 * The shipped document is `name name_words description params namespace` — a
 * long, parameter-heavy text that gets mean-pooled into one 384-dim vector.
 * A tool with twenty parameters therefore has its description diluted by
 * twenty field names. This probe asks whether a *second, short* view
 * (`name + description`, no parameters) gives the dense channel a sharper
 * signal, and whether fusing three views beats fusing two.
 *
 * Both stores are real zvec collections over the same documents; the short one
 * only drops text, so nothing here changes the corpus or the queries.
 *
 * Run: npx tsx benchmarks/run_docview.ts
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
const OUT_PATH = join(HERE, "results", "docview_results.json");

const FINAL_K = 8;
const POOL = 128;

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

/** Header only: the name, its words, the description. No parameters, no namespace. */
function shortView(tool: CorpusTool): string {
  return [tool.name, tool.name.replaceAll("_", " "), tool.description ?? ""]
    .filter((part) => part.trim())
    .join(" ");
}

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

/** Paired bootstrap on R@8 differences over the same queries. */
function pairedDelta(a: readonly Row[], b: readonly Row[], k: number, seed = 20261024) {
  const score = (row: Row) => (firstHitRank(row, k) > 0 ? 1 : 0);
  const diffs = a.map((row, i) => score(row) - score(b[i]));
  const random = mulberry32(seed);
  const means: number[] = [];
  for (let iteration = 0; iteration < 2000; iteration++) {
    let total = 0;
    for (let i = 0; i < diffs.length; i++) total += diffs[Math.floor(random() * diffs.length)];
    means.push(total / diffs.length);
  }
  means.sort((x, y) => x - y);
  const delta = diffs.reduce((sum, value) => sum + value, 0) / diffs.length;
  return {
    delta,
    ci95: [percentile(means, 0.025), percentile(means, 0.975)] as [number, number],
    wins: diffs.filter((value) => value > 1e-9).length,
    losses: diffs.filter((value) => value < -1e-9).length,
  };
}

/** Weighted min-max fusion over named lists, renormalized over the live ones. */
function fuse(lists: Array<{ hits: readonly SearchHit[]; weight: number }>, k: number): string[] {
  const active = lists
    .map((list) => ({ scores: normalizeScores(list.hits), weight: list.weight }))
    .filter((list) => list.scores.size > 0);
  if (active.length === 0) return [];
  const total = active.reduce((sum, list) => sum + list.weight, 0) || 1;
  const merged = new Map<string, number>();
  for (const list of active) {
    for (const [id, score] of list.scores) {
      merged.set(id, (merged.get(id) ?? 0) + (list.weight / total) * score);
    }
  }
  return [...merged.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, k)
    .map(([id]) => id);
}

async function main() {
  if (!existsSync(CORPUS_PATH) || !existsSync(QUERIES_PATH)) {
    throw new Error("run export_dataset.py first: corpus.json / queries.json are missing");
  }
  const corpus = JSON.parse(readFileSync(CORPUS_PATH, "utf8")) as CorpusTool[];
  const queries = JSON.parse(readFileSync(QUERIES_PATH, "utf8")) as QueryItem[];

  const full = await ZvecToolIndex.openOrBuild(
    corpus.map((tool) => ({ id: tool.id, text: buildDocument(tool) })),
    join(STORE_DIR, "pi-text"),
    join(STORE_DIR, "pi-text.meta.json"),
  );
  const short = await ZvecToolIndex.openOrBuild(
    corpus.map((tool) => ({ id: tool.id, text: shortView(tool) })),
    join(STORE_DIR, "pi-short"),
    join(STORE_DIR, "pi-short.meta.json"),
  );
  for (const [label, index] of [
    ["pi-text", full],
    ["pi-short", short],
  ] as const) {
    if (index.isFallback) throw new Error(`${label}: zvec unavailable`);
    console.log(`${label.padEnd(10)} ${index.origin} ${index.buildMs.toFixed(0)}ms`);
  }

  /** Per query, the four candidate lists every configuration draws from. */
  interface Views {
    query: QueryItem;
    denseFull: SearchHit[];
    denseShort: SearchHit[];
    ftsFull: SearchHit[];
    ftsShort: SearchHit[];
  }
  const views: Views[] = [];
  for (const query of queries) {
    const [denseFull, denseShort, ftsFull, ftsShort] = await Promise.all([
      full.searchDense(query.query, POOL),
      short.searchDense(query.query, POOL),
      full.searchLexical(query.query, POOL),
      short.searchLexical(query.query, POOL),
    ]);
    views.push({ query, denseFull, denseShort, ftsFull, ftsShort });
  }

  const configs: Array<{
    id: string;
    label: string;
    pick: (view: Views) => Array<{ hits: readonly SearchHit[]; weight: number }>;
  }> = [
    {
      id: "dense_full",
      label: "dense on the shipped document",
      pick: (v) => [{ hits: v.denseFull, weight: 1 }],
    },
    {
      id: "dense_short",
      label: "dense on name+description only",
      pick: (v) => [{ hits: v.denseShort, weight: 1 }],
    },
    {
      id: "fts_short",
      label: "FTS on name+description only",
      pick: (v) => [{ hits: v.ftsShort, weight: 1 }],
    },
    {
      id: "two_shipped",
      label: "dense_full + FTS_full 0.5/0.5 (shipped, pool 128)",
      pick: (v) => [
        { hits: v.denseFull, weight: 0.5 },
        { hits: v.ftsFull, weight: 0.5 },
      ],
    },
    {
      id: "two_short",
      label: "dense_short + FTS_short 0.5/0.5",
      pick: (v) => [
        { hits: v.denseShort, weight: 0.5 },
        { hits: v.ftsShort, weight: 0.5 },
      ],
    },
    {
      id: "three_dense2",
      label: "dense_full + dense_short + FTS_full 0.35/0.35/0.30",
      pick: (v) => [
        { hits: v.denseFull, weight: 0.35 },
        { hits: v.denseShort, weight: 0.35 },
        { hits: v.ftsFull, weight: 0.3 },
      ],
    },
    {
      id: "three_dense2b",
      label: "dense_full + dense_short + FTS_full 0.3/0.3/0.4",
      pick: (v) => [
        { hits: v.denseFull, weight: 0.3 },
        { hits: v.denseShort, weight: 0.3 },
        { hits: v.ftsFull, weight: 0.4 },
      ],
    },
    {
      id: "four",
      label: "dense_full + dense_short + FTS_full + FTS_short 0.3/0.3/0.25/0.15",
      pick: (v) => [
        { hits: v.denseFull, weight: 0.3 },
        { hits: v.denseShort, weight: 0.3 },
        { hits: v.ftsFull, weight: 0.25 },
        { hits: v.ftsShort, weight: 0.15 },
      ],
    },
    {
      id: "short_only_two",
      label: "dense_short + FTS_full 0.5/0.5",
      pick: (v) => [
        { hits: v.denseShort, weight: 0.5 },
        { hits: v.ftsFull, weight: 0.5 },
      ],
    },
  ];

  const rowsById = new Map<string, Row[]>();
  for (const config of configs) {
    const rows: Row[] = [];
    for (const view of views) {
      const started = process.hrtime.bigint();
      const ranked = fuse(config.pick(view), FINAL_K);
      const ms = Number(process.hrtime.bigint() - started) / 1e6;
      rows.push({
        id: view.query.id,
        category: view.query.category,
        expected: view.query.expected,
        ranked,
        ms,
      });
    }
    rowsById.set(config.id, rows);
    const summary = summarize(rows);
    console.log(
      `${config.id.padEnd(14)} R@1=${(summary.recall_at_1 * 100).toFixed(1)}%  ` +
        `R@4=${(summary.recall_at_4 * 100).toFixed(1)}%  R@8=${(summary.recall_at_8 * 100).toFixed(1)}%  ` +
        `MRR=${summary.mrr_at_8.toFixed(4)}  fuse p50=${summary.latency_ms.p50.toFixed(2)}ms`,
    );
  }

  const baseline = rowsById.get("two_shipped")!;
  const paired: Array<Record<string, unknown>> = [];
  console.log("\nvs two_shipped (paired, 2000x query bootstrap)");
  for (const config of configs) {
    if (config.id === "two_shipped") continue;
    const rows = rowsById.get(config.id)!;
    const d8 = pairedDelta(rows, baseline, 8);
    const d4 = pairedDelta(rows, baseline, 4);
    const d1 = pairedDelta(rows, baseline, 1);
    paired.push({ id: config.id, at1: d1, at4: d4, at8: d8 });
    console.log(
      `${config.id.padEnd(14)} R@1 ${(d1.delta * 100).toFixed(2)}pp ` +
        `[${(d1.ci95[0] * 100).toFixed(2)},${(d1.ci95[1] * 100).toFixed(2)}]  ` +
        `R@4 ${(d4.delta * 100).toFixed(2)}pp ` +
        `[${(d4.ci95[0] * 100).toFixed(2)},${(d4.ci95[1] * 100).toFixed(2)}]  ` +
        `R@8 ${(d8.delta * 100).toFixed(2)}pp [${(d8.ci95[0] * 100).toFixed(2)},${(d8.ci95[1] * 100).toFixed(2)}]  ` +
        `W/L ${d8.wins}/${d8.losses}`,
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
          short_view: "name + name_words + description",
        },
        configs: configs.map((config) => ({
          id: config.id,
          label: config.label,
          summary: summarize(rowsById.get(config.id)!),
        })),
        paired_vs_two_shipped: paired,
      },
      null,
      2,
    ),
  );
  console.log(`\nwrote ${OUT_PATH}`);
  full.close();
  short.close();
}

await main();
