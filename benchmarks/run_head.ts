/**
 * Can anything lift the *head* of the ranking?
 *
 * Recall@8 is 91.0% and 82% of the residual is missed by the installed Pi too,
 * so the remaining headroom is not "find the tool" but "put it first": 60.8%
 * of queries already have the gold in the top 8, and 39.2% have it at 2–8.
 * The fusion and the pool are exhausted (see REPORT §5); the two things left
 * are a second document view and a name-match signal.
 *
 * This probe measures both at the *shipped* pool (64), on the same cached zvec
 * stores the extension builds, and reports R@1 / R@4 / MRR with a paired
 * bootstrap against the shipped configuration:
 *
 *   1. a second dense view over `name + name_words + description` (the long
 *      shipped document dilutes the description with parameter names), alone
 *      and together with the name-only store that `run_channels.ts` built;
 *   2. a name-match boost applied after fusion: the idf-weighted share of the
 *      query's content tokens that also appear in a tool's name. Pi gets the
 *      same advantage structurally — it does not put the name in the text at
 *      all, it scores a separate field at 3x weight (REPORT §2).
 *
 * Run: npx tsx benchmarks/run_head.ts
 *      → benchmarks/results/head_results.json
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
const OUT_PATH = join(HERE, "results", "head_results.json");

/** Shipped values. */
const FINAL_K = 8;
const POOL = 64;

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

/** Words that carry no tool identity; kept out of the name-match ratio. */
const STOP = new Set([
  "the",
  "and",
  "for",
  "with",
  "from",
  "into",
  "that",
  "this",
  "what",
  "when",
  "which",
  "your",
  "you",
  "can",
  "could",
  "would",
  "should",
  "please",
  "tell",
  "give",
  "show",
  "using",
  "use",
  "get",
  "list",
  "find",
  "search",
  "tool",
  "function",
  "call",
  "need",
  "want",
  "how",
  "many",
  "much",
  "there",
  "here",
  "have",
  "has",
  "are",
  "was",
  "were",
  "will",
  "all",
  "any",
  "not",
  "but",
  "then",
  "than",
  "them",
  "they",
]);

const tokens = (text: string): string[] =>
  text
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((token) => token.length > 2 && !STOP.has(token));

/** name + name_words + description: the same text `run_docview.ts` measured. */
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
  for (let i = 0; i < window.length; i++) if (row.expected.includes(window[i])) return i + 1;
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

function pairedDelta(a: readonly Row[], b: readonly Row[], k: number, seed = 20261025) {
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
  return {
    delta: diffs.reduce((sum, value) => sum + value, 0) / diffs.length,
    ci95: [percentile(means, 0.025), percentile(means, 0.975)] as [number, number],
    wins: diffs.filter((value) => value > 1e-9).length,
    losses: diffs.filter((value) => value < -1e-9).length,
  };
}

interface List {
  hits: readonly SearchHit[];
  weight: number;
}

/** Weighted min-max fusion, renormalized over the views that returned hits. */
function fuse(lists: readonly List[]): Map<string, number> {
  const active = lists
    .map((list) => ({ scores: normalizeScores(list.hits), weight: list.weight }))
    .filter((list) => list.weight > 0 && list.scores.size > 0);
  const merged = new Map<string, number>();
  if (active.length === 0) return merged;
  const total = active.reduce((sum, list) => sum + list.weight, 0) || 1;
  for (const list of active) {
    for (const [id, score] of list.scores) {
      merged.set(id, (merged.get(id) ?? 0) + (list.weight / total) * score);
    }
  }
  return merged;
}

async function main() {
  if (!existsSync(CORPUS_PATH) || !existsSync(QUERIES_PATH)) {
    throw new Error("run export_dataset.py first: corpus.json / queries.json are missing");
  }
  const corpus = JSON.parse(readFileSync(CORPUS_PATH, "utf8")) as CorpusTool[];
  const queries = JSON.parse(readFileSync(QUERIES_PATH, "utf8")) as QueryItem[];
  const byId = new Map(corpus.map((tool) => [tool.id, tool]));

  const docs = corpus.map((tool) => ({ id: tool.id, text: buildDocument(tool) }));
  const shorts = corpus.map((tool) => ({ id: tool.id, text: shortView(tool) }));
  const names = corpus.map((tool) => ({ id: tool.id, text: tool.name }));
  // The same shipped document with the description appended a second time: one
  // store, one embedding, no extra latency — the cheapest way to ask whether
  // "the description is diluted by the parameter names" is a weighting problem.
  const desc2s = corpus.map((tool) => ({
    id: tool.id,
    text: `${buildDocument(tool)} ${tool.description ?? ""}`.trim(),
  }));

  const full = await ZvecToolIndex.openOrBuild(
    docs,
    join(STORE_DIR, "pi-text"),
    join(STORE_DIR, "pi-text.meta.json"),
  );
  const short = await ZvecToolIndex.openOrBuild(
    shorts,
    join(STORE_DIR, "pi-short"),
    join(STORE_DIR, "pi-short.meta.json"),
  );
  const name = await ZvecToolIndex.openOrBuild(
    names,
    join(STORE_DIR, "pi-name"),
    join(STORE_DIR, "pi-name.meta.json"),
  );
  const desc2 = await ZvecToolIndex.openOrBuild(
    desc2s,
    join(STORE_DIR, "pi-text-desc2"),
    join(STORE_DIR, "pi-text-desc2.meta.json"),
  );
  for (const [label, index] of [
    ["pi-text", full],
    ["pi-short", short],
    ["pi-name", name],
    ["pi-desc2", desc2],
  ] as const) {
    if (index.isFallback) throw new Error(`${label}: zvec unavailable, refusing to report`);
    console.log(`${label.padEnd(10)} ${index.origin} ${index.buildMs.toFixed(0)}ms`);
  }

  // --- the name-match signal -----------------------------------------------
  // idf over tool names, so "weather" (23 tools) counts for less than
  // "tickets" (1 tool). A query that names the tool is then worth a lot.
  const nameTokens = new Map<string, Set<string>>();
  const df = new Map<string, number>();
  for (const tool of corpus) {
    const set = new Set(tokens(tool.name.replaceAll("_", " ")));
    nameTokens.set(tool.id, set);
    for (const token of set) df.set(token, (df.get(token) ?? 0) + 1);
  }
  const idf = (token: string): number =>
    Math.log((corpus.length + 1) / ((df.get(token) ?? 0) + 0.5));
  const queryTokens = new Map<string, string[]>();
  for (const item of queries) queryTokens.set(item.id, [...new Set(tokens(item.query))]);
  const coverageCache = new Map<string, number>();
  const nameCoverage = (queryId: string, toolId: string): number => {
    const key = `${queryId}\u0000${toolId}`;
    const cached = coverageCache.get(key);
    if (cached !== undefined) return cached;
    const wanted = queryTokens.get(queryId) ?? [];
    const have = nameTokens.get(toolId);
    let total = 0;
    let hit = 0;
    for (const token of wanted) {
      const weight = idf(token);
      total += weight;
      if (have?.has(token)) hit += weight;
    }
    const value = total === 0 ? 0 : hit / total;
    coverageCache.set(key, value);
    return value;
  };

  /** Per query, the five candidate lists every configuration draws from. */
  interface Views {
    query: QueryItem;
    denseFull: SearchHit[];
    denseShort: SearchHit[];
    denseName: SearchHit[];
    denseDesc2: SearchHit[];
    ftsFull: SearchHit[];
    ftsShort: SearchHit[];
    ftsDesc2: SearchHit[];
  }
  const views: Views[] = [];
  for (const query of queries) {
    const [denseFull, denseShort, denseName, denseDesc2, ftsFull, ftsShort, ftsDesc2] =
      await Promise.all([
        full.searchDense(query.query, POOL),
        short.searchDense(query.query, POOL),
        name.searchDense(query.query, POOL),
        desc2.searchDense(query.query, POOL),
        full.searchLexical(query.query, POOL),
        short.searchLexical(query.query, POOL),
        desc2.searchLexical(query.query, POOL),
      ]);
    views.push({
      query,
      denseFull,
      denseShort,
      denseName,
      denseDesc2,
      ftsFull,
      ftsShort,
      ftsDesc2,
    });
  }

  // --- what dropping the parameters costs and buys, per channel --------------
  // A tool that disappears from the short FTS list is one whose match was carried
  // by a parameter name; a tool that appears only there is one whose BM25 score
  // was being diluted by its own signature and long-document normalization.
  const ftsAblation = {
    pool: POOL,
    full_pool: 0,
    short_pool: 0,
    both_pool: 0,
    full_only_pool: 0,
    short_only_pool: 0,
    neither_pool: 0,
    full_at8: 0,
    short_at8: 0,
  };
  for (const view of views) {
    const gold = view.query.expected[0];
    const inFull = view.ftsFull.slice(0, POOL).some((hit) => hit.id === gold);
    const inShort = view.ftsShort.slice(0, POOL).some((hit) => hit.id === gold);
    if (inFull) ftsAblation.full_pool += 1;
    if (inShort) ftsAblation.short_pool += 1;
    if (inFull && inShort) ftsAblation.both_pool += 1;
    else if (inFull) ftsAblation.full_only_pool += 1;
    else if (inShort) ftsAblation.short_only_pool += 1;
    else ftsAblation.neither_pool += 1;
    if (view.ftsFull.slice(0, FINAL_K).some((hit) => hit.id === gold)) ftsAblation.full_at8 += 1;
    if (view.ftsShort.slice(0, FINAL_K).some((hit) => hit.id === gold)) ftsAblation.short_at8 += 1;
  }
  console.log(
    `\nFTS gold coverage  full: ${ftsAblation.full_pool} pool / ${ftsAblation.full_at8} @8  ` +
      `short: ${ftsAblation.short_pool} / ${ftsAblation.short_at8}  ` +
      `both ${ftsAblation.both_pool}  full-only ${ftsAblation.full_only_pool}  ` +
      `short-only ${ftsAblation.short_only_pool}  neither ${ftsAblation.neither_pool}`,
  );

  interface Config {
    id: string;
    label: string;
    lists: (view: Views) => List[];
  }
  // The FTS half is where the parameters hurt hardest: zvec's BM25 indexes the
  // whole document, and every schema property adds a term *and* length to the
  // document it is scored in, so a tool with twenty parameters is penalized by
  // its own signature. `ftsShort` is the same lexical index over
  // `name + name_words + description` only — same tokenizer, same analyzer, no
  // parameter names and no namespace.
  const configs: Config[] = [
    {
      id: "shipped",
      label: "dense_full + FTS_full 0.5/0.5",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.5 },
        { hits: v.ftsFull, weight: 0.5 },
      ],
    },
    {
      id: "fts_noparam",
      label: "dense_full + FTS on name+description (no parameters) 0.5/0.5",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.5 },
        { hits: v.ftsShort, weight: 0.5 },
      ],
    },
    {
      id: "fts_noparam_45",
      label: "dense_full 0.55 + FTS on name+description 0.45",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.55 },
        { hits: v.ftsShort, weight: 0.45 },
      ],
    },
    {
      id: "fts_mix",
      label: "dense_full 0.4 + FTS_full 0.3 + FTS on name+description 0.3",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.4 },
        { hits: v.ftsFull, weight: 0.3 },
        { hits: v.ftsShort, weight: 0.3 },
      ],
    },
    {
      id: "fts_short_only",
      label: "FTS on name+description alone (lexical channel only)",
      lists: (v) => [{ hits: v.ftsShort, weight: 1 }],
    },
    {
      id: "fts_full_only",
      label: "FTS on the shipped document alone (lexical channel only)",
      lists: (v) => [{ hits: v.ftsFull, weight: 1 }],
    },
    {
      id: "desc2",
      label: "description twice, single store: dense + FTS 0.5/0.5",
      lists: (v) => [
        { hits: v.denseDesc2, weight: 0.5 },
        { hits: v.ftsDesc2, weight: 0.5 },
      ],
    },
    {
      id: "desc2_short",
      label: "dense_desc2 + dense_short + FTS_full 0.3/0.3/0.4",
      lists: (v) => [
        { hits: v.denseDesc2, weight: 0.3 },
        { hits: v.denseShort, weight: 0.3 },
        { hits: v.ftsFull, weight: 0.4 },
      ],
    },
    {
      id: "short_view",
      label: "dense_short + FTS_full 0.5/0.5",
      lists: (v) => [
        { hits: v.denseShort, weight: 0.5 },
        { hits: v.ftsFull, weight: 0.5 },
      ],
    },
    {
      id: "two_dense",
      label: "dense_full + dense_short + FTS_full 0.3/0.3/0.4",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.3 },
        { hits: v.denseShort, weight: 0.3 },
        { hits: v.ftsFull, weight: 0.4 },
      ],
    },
    {
      id: "two_dense_bal",
      label: "dense_full + dense_short + FTS_full 0.35/0.35/0.30",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.35 },
        { hits: v.denseShort, weight: 0.35 },
        { hits: v.ftsFull, weight: 0.3 },
      ],
    },
    {
      id: "dense_trio",
      label: "dense_full + dense_short + dense_name + FTS_full 0.28/0.28/0.14/0.30",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.28 },
        { hits: v.denseShort, weight: 0.28 },
        { hits: v.denseName, weight: 0.14 },
        { hits: v.ftsFull, weight: 0.3 },
      ],
    },
    {
      id: "four_views",
      label: "dense_full + dense_short + FTS_full + FTS_short 0.3/0.3/0.25/0.15",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.3 },
        { hits: v.denseShort, weight: 0.3 },
        { hits: v.ftsFull, weight: 0.25 },
        { hits: v.ftsShort, weight: 0.15 },
      ],
    },
  ];

  const boosts = [0, 0.05, 0.1, 0.2, 0.4];
  const rowsById = new Map<string, Row[]>();
  const table: Array<Record<string, unknown>> = [];
  for (const config of configs) {
    for (const boost of boosts) {
      const id = boost === 0 ? config.id : `${config.id}+name${boost}`;
      const rows: Row[] = [];
      for (const view of views) {
        const started = process.hrtime.bigint();
        const fused = fuse(config.lists(view));
        const scored: Array<[string, number]> = [];
        for (const [toolId, score] of fused) {
          scored.push([toolId, score + boost * nameCoverage(view.query.id, toolId)]);
        }
        scored.sort((a, b) => b[1] - a[1]);
        const ms = Number(process.hrtime.bigint() - started) / 1e6;
        rows.push({
          id: view.query.id,
          category: view.query.category,
          expected: view.query.expected,
          ranked: scored.slice(0, FINAL_K).map(([toolId]) => toolId),
          ms,
        });
      }
      rowsById.set(id, rows);
      const summary = summarize(rows);
      table.push({ id, label: `${config.label}${boost === 0 ? "" : ` + ${boost}·name`}`, summary });
      console.log(
        `${id.padEnd(26)} R@1=${(summary.recall_at_1 * 100).toFixed(1)}%  ` +
          `R@4=${(summary.recall_at_4 * 100).toFixed(1)}%  ` +
          `R@8=${(summary.recall_at_8 * 100).toFixed(1)}%  ` +
          `MRR=${summary.mrr_at_8.toFixed(4)}  rank p50=${summary.latency_ms.p50.toFixed(3)}ms`,
      );
    }
  }

  // --- head re-rank: permute the fused window by one view -------------------
  // R@8 is unchanged for window<=8 (same set, different order); a window of 16
  // can also swap candidates in and out. This is the cheapest possible "second
  // stage", so it is worth knowing whether a view already in the union can
  // order the head on its own.
  type ViewName = "denseFull" | "denseShort" | "denseName" | "ftsFull" | "ftsShort" | "max";
  const reorders: Array<{ id: string; view: ViewName; window: number }> = [
    { id: "two_dense|head8_short", view: "denseShort", window: 8 },
    { id: "two_dense|head8_full", view: "denseFull", window: 8 },
    { id: "two_dense|head8_fts", view: "ftsFull", window: 8 },
    { id: "two_dense|head8_max", view: "max", window: 8 },
    { id: "two_dense|head16_short", view: "denseShort", window: 16 },
    { id: "two_dense|head16_max", view: "max", window: 16 },
    { id: "shipped|head8_short", view: "denseShort", window: 8 },
  ];
  const reorderRows: Array<Record<string, unknown>> = [];
  for (const spec of reorders) {
    const baseConfig = configs.find((config) => config.id === "two_dense")!;
    const lists = spec.id.startsWith("shipped") ? configs[0] : baseConfig;
    const rows: Row[] = [];
    for (const view of views) {
      const started = process.hrtime.bigint();
      const fused = fuse(lists.lists(view));
      const order = [...fused.entries()].sort((a, b) => b[1] - a[1]).map(([toolId]) => toolId);
      const signal =
        spec.view === "max"
          ? (() => {
              const left = normalizeScores(view.denseFull);
              const right = normalizeScores(view.denseShort);
              const out = new Map<string, number>(left);
              for (const [toolId, score] of right) {
                out.set(toolId, Math.max(out.get(toolId) ?? 0, score));
              }
              return out;
            })()
          : normalizeScores(view[spec.view]);
      const head = order.slice(0, spec.window);
      head.sort((a, b) => (signal.get(b) ?? 0) - (signal.get(a) ?? 0));
      const ms = Number(process.hrtime.bigint() - started) / 1e6;
      rows.push({
        id: view.query.id,
        category: view.query.category,
        expected: view.query.expected,
        ranked: [...head, ...order.slice(spec.window)].slice(0, FINAL_K),
        ms,
      });
    }
    rowsById.set(spec.id, rows);
    const summary = summarize(rows);
    table.push({
      id: spec.id,
      label: `head re-rank by ${spec.view}, window ${spec.window}`,
      summary,
    });
    reorderRows.push({ id: spec.id, summary });
    console.log(
      `${spec.id.padEnd(26)} R@1=${(summary.recall_at_1 * 100).toFixed(1)}%  ` +
        `R@4=${(summary.recall_at_4 * 100).toFixed(1)}%  ` +
        `R@8=${(summary.recall_at_8 * 100).toFixed(1)}%  ` +
        `MRR=${summary.mrr_at_8.toFixed(4)}  rank p50=${summary.latency_ms.p50.toFixed(3)}ms`,
    );
  }

  const baseline = rowsById.get("shipped")!;
  const paired: Array<Record<string, unknown>> = [];
  console.log("\nvs shipped (pool 64, paired 2000x query bootstrap)");
  for (const [id, rows] of rowsById) {
    if (id === "shipped") continue;
    const d1 = pairedDelta(rows, baseline, 1);
    const d4 = pairedDelta(rows, baseline, 4);
    const d8 = pairedDelta(rows, baseline, 8);
    paired.push({ id, at1: d1, at4: d4, at8: d8 });
    if (!id.startsWith("shipped")) {
      console.log(
        `${id.padEnd(26)} R@1 ${(d1.delta * 100).toFixed(2)}pp ` +
          `[${(d1.ci95[0] * 100).toFixed(2)},${(d1.ci95[1] * 100).toFixed(2)}]  ` +
          `R@4 ${(d4.delta * 100).toFixed(2)}pp ` +
          `[${(d4.ci95[0] * 100).toFixed(2)},${(d4.ci95[1] * 100).toFixed(2)}]  ` +
          `R@8 ${(d8.delta * 100).toFixed(2)}pp [${(d8.ci95[0] * 100).toFixed(2)},${(d8.ci95[1] * 100).toFixed(2)}]`,
      );
    }
  }

  // Where does the boost help and hurt? Same buckets the report uses.
  const best = "two_dense+name0.1";
  const bestRows = rowsById.get(best) ?? [];
  const byCategory: Record<string, { queries: number; shipped_at1: number; boosted_at1: number }> =
    {};
  baseline.forEach((row, index) => {
    const bucket = (byCategory[row.category] ??= { queries: 0, shipped_at1: 0, boosted_at1: 0 });
    bucket.queries += 1;
    bucket.shipped_at1 += firstHitRank(row, 1) > 0 ? 1 : 0;
    const other = bestRows[index];
    bucket.boosted_at1 += other !== undefined && firstHitRank(other, 1) > 0 ? 1 : 0;
  });

  writeFileSync(
    OUT_PATH,
    `${JSON.stringify(
      {
        meta: {
          generated_at: new Date().toISOString(),
          final_k: FINAL_K,
          pool: POOL,
          short_view: "name + name_words + description",
          name_view: "tool name only",
          name_boost:
            "idf-weighted share of query content tokens present in the tool name, added after fusion",
          stores: ["pi-text", "pi-short", "pi-name", "pi-text-desc2"],
          fts_parameters_ablation: ftsAblation,
          tool_count: byId.size,
        },
        configs: table,
        paired_vs_shipped: paired,
        head_rerank: reorderRows,
        by_category_at1: { boosted: best, ...byCategory },
      },
      null,
      2,
    )}\n`,
  );
  console.log(`\nwrote ${OUT_PATH}`);
  full.close();
  short.close();
  name.close();
  desc2.close();
}

await main();
