/**
 * Multi-channel retrieval probe: how far does R@8 go when zvec is asked for
 * more than dense + one FTS list?
 *
 * The shipped index fuses two lists over a 16-candidate pool. `run_retrieval.ts`
 * already showed that widening that pool is worth ~+1.7pp R@8 and that the
 * fusion arithmetic is not the bottleneck. This probe keeps the widened pool and
 * changes *what is fused*:
 *
 *   dense    cosine over the tool document embedding (as shipped)
 *   std      zvec FTS, standard tokenizer + stemmer (as shipped)
 *   ngram    zvec FTS, ngram(4,4) tokenizer — matches fragments of identifiers
 *            (`mail` inside `send_email`) that the standard tokenizer treats as
 *            one opaque token
 *   name     zvec FTS over a tool-name-only store — a name match is the single
 *            most precise signal in tool selection, and the shipped document
 *            text dilutes it with prose
 *
 * The extra channels live in their own zvec stores, because the tokenizer is
 * baked into the FTS index at build time. Nothing here changes the extension's
 * schema: this is the experiment that decides whether a second field is worth
 * the on-disk cost.
 *
 * Run: npx tsx benchmarks/run_channels.ts
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { buildDocument, type ToolDocumentSource } from "../src/document.ts";
import { normalizeScores, type SearchHit } from "../src/fusion.ts";
import { ZvecToolIndex } from "../src/zvec-index.ts";
import { requirePiToolSearch } from "./pi-baseline.ts";

const HERE = join(fileURLToPath(import.meta.url), "..");
const CORPUS_PATH = join(HERE, "corpus.json");
const QUERIES_PATH = join(HERE, "queries.json");
const STORE_DIR = join(HERE, ".zvec-index");
const RESULTS_PATH = join(HERE, "results", "channels_results.json");

/** Pi's `DEFAULT_TOOL_SEARCH_LIMIT`: how many tools one call loads. */
const FINAL_K = 8;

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

interface ToolDocument {
  id: string;
  text: string;
}

type ChannelName = "dense" | "std" | "ngram" | "name";

interface ProbeConfig {
  id: string;
  label: string;
  pool: number;
  /** Channel → weight; weights are renormalized over the channels that fired. */
  channels: Array<[ChannelName, number]>;
}

const CONFIGS: ProbeConfig[] = [
  {
    id: "two_p128",
    label: "dense/std 0.5/0.5, pool 128 (current best)",
    pool: 128,
    channels: [
      ["dense", 0.5],
      ["std", 0.5],
    ],
  },
  {
    id: "h3_442",
    label: "dense/std/ngram 0.40/0.40/0.20",
    pool: 128,
    channels: [
      ["dense", 0.4],
      ["std", 0.4],
      ["ngram", 0.2],
    ],
  },
  {
    id: "h3_4515",
    label: "dense/std/ngram 0.45/0.40/0.15",
    pool: 128,
    channels: [
      ["dense", 0.45],
      ["std", 0.4],
      ["ngram", 0.15],
    ],
  },
  {
    id: "h3_532",
    label: "dense/std/ngram 0.50/0.30/0.20",
    pool: 128,
    channels: [
      ["dense", 0.5],
      ["std", 0.3],
      ["ngram", 0.2],
    ],
  },
  {
    id: "h3_343",
    label: "dense/std/ngram 0.30/0.40/0.30",
    pool: 128,
    channels: [
      ["dense", 0.3],
      ["std", 0.4],
      ["ngram", 0.3],
    ],
  },
  {
    id: "h3_433",
    label: "dense/std/ngram equal thirds",
    pool: 128,
    channels: [
      ["dense", 1 / 3],
      ["std", 1 / 3],
      ["ngram", 1 / 3],
    ],
  },
  {
    id: "h3_name_2525",
    label: "dense/std/ngram/name 0.30/0.30/0.20/0.20",
    pool: 128,
    channels: [
      ["dense", 0.3],
      ["std", 0.3],
      ["ngram", 0.2],
      ["name", 0.2],
    ],
  },
  {
    id: "h3_name_1515",
    label: "dense/std/ngram/name 0.35/0.30/0.15/0.20",
    pool: 128,
    channels: [
      ["dense", 0.35],
      ["std", 0.3],
      ["ngram", 0.15],
      ["name", 0.2],
    ],
  },
  {
    id: "h3_name_1101",
    label: "dense/std/ngram/name 0.35/0.35/0.20/0.10",
    pool: 128,
    channels: [
      ["dense", 0.35],
      ["std", 0.35],
      ["ngram", 0.2],
      ["name", 0.1],
    ],
  },
  {
    id: "h3_442_p64",
    label: "dense/std/ngram 0.40/0.40/0.20, pool 64",
    pool: 64,
    channels: [
      ["dense", 0.4],
      ["std", 0.4],
      ["ngram", 0.2],
    ],
  },
  {
    id: "h3_name_2525_p64",
    label: "dense/std/ngram/name 0.30/0.30/0.20/0.20, pool 64",
    pool: 64,
    channels: [
      ["dense", 0.3],
      ["std", 0.3],
      ["ngram", 0.2],
      ["name", 0.2],
    ],
  },
];

interface Row {
  id: string;
  category: string;
  expected: string[];
  ranked: string[];
  ms: number;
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
  const latencies = rows.map((row) => row.ms).sort((a, b) => a - b);
  return {
    recall_at_1: mean(at1),
    recall_at_4: mean(at4),
    recall_at_8: mean(at8),
    mrr_at_8: mean(reciprocal),
    ci95_recall_at_8: bootstrapCi(at8),
    latency_ms: { p50: percentile(latencies, 0.5), p95: percentile(latencies, 0.95) },
  };
}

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

/**
 * Weighted fusion over an arbitrary channel set. Each list is min-max
 * normalized on its own, then the weights are renormalized over the channels
 * that actually returned hits: a query the ngram store reduces to nothing must
 * not silently lose 20% of its score budget.
 */
function fuseChannels(
  lists: Array<{ name: ChannelName; hits: readonly SearchHit[]; weight: number }>,
  k: number,
): string[] {
  const active = lists
    .map((list) => ({ scores: normalizeScores(list.hits), weight: list.weight }))
    .filter((list) => list.scores.size > 0);
  if (active.length === 0) return [];
  if (active.length === 1) {
    return [...active[0].scores.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, k)
      .map(([id]) => id);
  }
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
  const documents: ToolDocument[] = corpus.map((tool) => ({
    id: tool.id,
    text: buildDocument(tool),
  }));
  const names: ToolDocument[] = corpus.map((tool) => ({ id: tool.id, text: tool.name }));

  const std = await ZvecToolIndex.openOrBuild(
    documents,
    join(STORE_DIR, "pi-text"),
    join(STORE_DIR, "pi-text.meta.json"),
  );
  const ngram = await ZvecToolIndex.openOrBuild(
    documents,
    join(STORE_DIR, "pi-text-ngram4"),
    join(STORE_DIR, "pi-text-ngram4.meta.json"),
    { fts: { tokenizer: "ngram", extra: { ngram_min: 4, ngram_max: 4 } } },
  );
  const name = await ZvecToolIndex.openOrBuild(
    names,
    join(STORE_DIR, "pi-name"),
    join(STORE_DIR, "pi-name.meta.json"),
  );
  for (const [label, index] of [
    ["pi-text", std],
    ["pi-text-ngram4", ngram],
    ["pi-name", name],
  ] as const) {
    if (index.isFallback) throw new Error(`${label}: zvec unavailable, refusing to report`);
    console.log(`${label.padEnd(16)} ${index.origin} ${index.buildMs.toFixed(0)}ms`);
  }

  const rowsFor = new Map<string, Row[]>();
  const summaries = new Map<string, ReturnType<typeof summarize>>();

  // --- the installed Pi's tool_search, the number the chart compares against
  // Imported ranker *and* imported document builder: this row is what a user
  // gets from `tool_search` today, not an approximation of it.
  const piModule = (await import(pathToFileURL(requirePiToolSearch()).href)) as {
    createToolSearchDocument: (
      tool: CorpusTool,
      namespace?: unknown,
    ) => { name: string; text: string };
    Bm25Ranker: new () => {
      rank: (
        q: string,
        docs: { name: string; text: string }[],
        limit: number,
      ) => { name: string }[];
    };
  };
  const piRanker = new piModule.Bm25Ranker();
  const piDocuments = corpus.map((tool) => ({
    name: tool.id,
    text: piModule.createToolSearchDocument(tool, tool.namespace).text,
  }));
  const piRows: Row[] = [];
  for (const item of queries) {
    const started = process.hrtime.bigint();
    const ranked = piRanker.rank(item.query, piDocuments, FINAL_K).map((hit) => hit.name);
    const ms = Number(process.hrtime.bigint() - started) / 1e6;
    piRows.push({ id: item.id, category: item.category, expected: item.expected, ranked, ms });
  }
  rowsFor.set("bm25_pi", piRows);

  const indexFor = { std, ngram, name } as const;

  for (const config of CONFIGS) {
    const run = async (query: string) => {
      const lists = await Promise.all(
        config.channels.map(async ([channel, weight]) => {
          const hits =
            channel === "dense"
              ? await std.searchDense(query, config.pool)
              : await indexFor[channel].searchLexical(query, config.pool);
          return { name: channel, hits, weight };
        }),
      );
      return fuseChannels(lists, FINAL_K);
    };

    // Warm the path so the first query is not paying model load / JIT.
    await run(queries[0].query);

    const rows: Row[] = [];
    for (const item of queries) {
      const started = process.hrtime.bigint();
      const ranked = await run(item.query);
      const ms = Number(process.hrtime.bigint() - started) / 1e6;
      rows.push({ id: item.id, category: item.category, expected: item.expected, ranked, ms });
    }
    rowsFor.set(config.id, rows);

    const summary = summarize(rows);
    summaries.set(config.id, summary);
    console.log(
      `${config.id.padEnd(18)} R@1=${(summary.recall_at_1 * 100).toFixed(1)}%  ` +
        `R@4=${(summary.recall_at_4 * 100).toFixed(1)}%  ` +
        `R@8=${(summary.recall_at_8 * 100).toFixed(1)}%  ` +
        `MRR=${summary.mrr_at_8.toFixed(4)}  ` +
        `p50=${summary.latency_ms.p50.toFixed(1)}ms  p95=${summary.latency_ms.p95.toFixed(1)}ms`,
    );
  }

  // --- paired comparisons --------------------------------------------------
  const best = rowsFor.get("two_p128")!;
  console.log("\nvs two_p128 (paired, 2000x query bootstrap)");
  for (const config of CONFIGS) {
    if (config.id === "two_p128") continue;
    const rows = rowsFor.get(config.id)!;
    const d1 = pairedDelta(rows, best, 1);
    const d4 = pairedDelta(rows, best, 4);
    const d8 = pairedDelta(rows, best, 8);
    console.log(
      `${config.id.padEnd(18)} R@1 ${(d1.delta * 100).toFixed(2)}pp ` +
        `[${(d1.ci95[0] * 100).toFixed(2)},${(d1.ci95[1] * 100).toFixed(2)}]  ` +
        `R@4 ${(d4.delta * 100).toFixed(2)}pp [${(d4.ci95[0] * 100).toFixed(2)},${(d4.ci95[1] * 100).toFixed(2)}]  ` +
        `R@8 ${(d8.delta * 100).toFixed(2)}pp [${(d8.ci95[0] * 100).toFixed(2)},${(d8.ci95[1] * 100).toFixed(2)}]  ` +
        `W/L ${d8.wins}/${d8.losses}`,
    );
  }

  console.log("\nvs bm25_pi (paired)");
  for (const config of CONFIGS) {
    const rows = rowsFor.get(config.id)!;
    const d8 = pairedDelta(rows, piRows, 8);
    console.log(
      `${config.id.padEnd(18)} R@8 ${(d8.delta * 100).toFixed(2)}pp ` +
        `[${(d8.ci95[0] * 100).toFixed(2)},${(d8.ci95[1] * 100).toFixed(2)}]  ` +
        `W/L ${d8.wins}/${d8.losses}`,
    );
  }

  // --- where the channels disagree, by category ----------------------------
  const categories = [...new Set(queries.map((item) => item.category))].sort();
  const bestId = process.env.BEST ?? "h3_442";
  const bestRows = rowsFor.get(bestId) ?? best;
  console.log(`\nR@8 by category (${bestId} vs two_p128)`);
  for (const category of categories) {
    const a = bestRows.filter((row) => row.category === category);
    const b = best.filter((row) => row.category === category);
    const ra = a.filter((row) => firstHitRank(row, 8) > 0).length / a.length;
    const rb = b.filter((row) => firstHitRank(row, 8) > 0).length / b.length;
    console.log(
      `${category.padEnd(14)} n=${String(a.length).padStart(4)}  ` +
        `${(ra * 100).toFixed(1)}% vs ${(rb * 100).toFixed(1)}%  ` +
        `${((ra - rb) * 100).toFixed(1)}pp`,
    );
  }

  // --- persist -------------------------------------------------------------
  const results = {
    meta: {
      generated_at: new Date().toISOString(),
      node: process.version,
      corpus_tools: corpus.length,
      queries: {
        total: queries.length,
        by_category: Object.fromEntries(
          categories.map((category) => [
            category,
            queries.filter((item) => item.category === category).length,
          ]),
        ),
      },
      final_k: FINAL_K,
      baseline: "bm25_pi (installed Pi: imported Bm25Ranker + createToolSearchDocument)",
    },
    configs: CONFIGS.map((config) => ({
      id: config.id,
      label: config.label,
      pool: config.pool,
      channels: config.channels,
      overall: summaries.get(config.id),
      by_category: Object.fromEntries(
        categories.map((category) => [
          category,
          summarize(rowsFor.get(config.id)!.filter((row) => row.category === category)),
        ]),
      ),
    })),
    paired_vs_two_p128: CONFIGS.filter((config) => config.id !== "two_p128").map((config) => {
      const rows = rowsFor.get(config.id)!;
      return {
        id: config.id,
        at1: pairedDelta(rows, best, 1),
        at4: pairedDelta(rows, best, 4),
        at8: pairedDelta(rows, best, 8),
      };
    }),
    paired_vs_bm25: CONFIGS.map((config) => ({
      id: config.id,
      at8: pairedDelta(rowsFor.get(config.id)!, piRows, 8),
    })),
  };
  writeFileSync(RESULTS_PATH, `${JSON.stringify(results, null, 2)}\n`);
  console.log(`\n→ ${RESULTS_PATH}`);

  std.close();
  ngram.close();
  name.close();
}

await main();
