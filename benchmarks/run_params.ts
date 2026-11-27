/**
 * Which half of the parameters carries the signal?
 *
 * `run_head.ts` established the asymmetry: dropping the parameters from the
 * *dense* document is worth +1.75pp R@1, dropping them from the *lexical*
 * document costs −2.69pp. Both numbers are about the same text, so the next
 * question is what inside the parameter block does each channel want.
 *
 * A tool's parameter block is two different things concatenated: property names
 * (`location`, `subject`, `date`, `max_results` — short, exact, the anchors BM25
 * matches on) and the natural-language `description` strings attached to those
 * properties (a second copy of prose that the dense vector already has, only
 * per-field and nested). This probe builds one store for each half:
 *
 *   full    name name_words description <all names + all descriptions> namespace
 *   names   name name_words description <all names only>              namespace
 *   capped  name name_words description <first 40 parameter tokens>   namespace
 *
 * `capped` is the "keep the parameters but stop letting them eat the embedding"
 * variant — it is the only one of the three that is a *weighting* change rather
 * than a deletion.
 *
 * Every configuration is measured with the shipped pool (64) and compared to the
 * shipped ranker with a paired bootstrap, so the control row has to reproduce
 * 60.8 / 84.0 / 91.0 / 0.7150.
 *
 * Run: npx tsx benchmarks/run_params.ts
 *      → benchmarks/results/params_results.json
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { buildDocument, buildNameDocument, type ToolDocumentSource } from "../src/document.ts";
import { HYBRID_WEIGHTS, normalizeScores, type SearchHit } from "../src/fusion.ts";
import { ZvecToolIndex } from "../src/zvec-index.ts";

const HERE = join(fileURLToPath(import.meta.url), "..");
const CORPUS_PATH = join(HERE, "corpus.json");
const QUERIES_PATH = join(HERE, "queries.json");
const STORE_DIR = join(HERE, ".zvec-index");
const OUT_PATH = join(HERE, "results", "params_results.json");

const FINAL_K = 8;
const POOL = 64;
/** How many parameter tokens `capped` keeps. */
const PARAM_TOKEN_BUDGET = 40;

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

interface List {
  hits: readonly SearchHit[];
  weight: number;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Property names only, recursively. No `description` strings. */
function schemaNames(schema: unknown, parts: string[]): void {
  if (!isObject(schema)) return;
  if (isObject(schema.properties)) {
    for (const [name, property] of Object.entries(schema.properties)) {
      parts.push(name);
      schemaNames(property, parts);
    }
  }
  schemaNames(schema.items, parts);
  for (const key of ["anyOf", "oneOf", "allOf"]) {
    const variants = schema[key];
    if (Array.isArray(variants)) for (const variant of variants) schemaNames(variant, parts);
  }
}

/** The shipped parameter text (names + descriptions), used to count tokens. */
function schemaText(schema: unknown, parts: string[]): void {
  if (!isObject(schema)) return;
  if (typeof schema.description === "string") parts.push(schema.description);
  if (isObject(schema.properties)) {
    for (const [name, property] of Object.entries(schema.properties)) {
      parts.push(name);
      schemaText(property, parts);
    }
  }
  schemaText(schema.items, parts);
  for (const key of ["anyOf", "oneOf", "allOf"]) {
    const variants = schema[key];
    if (Array.isArray(variants)) for (const variant of variants) schemaText(variant, parts);
  }
}

const words = (text: string): string[] => text.split(/\s+/).filter((word) => word.length > 0);
const joinParts = (parts: readonly string[]): string =>
  parts
    .map((part) => part.trim())
    .filter((part) => part.length > 0)
    .join(" ");

function header(tool: CorpusTool): string[] {
  return [tool.name, tool.name.replaceAll("_", " "), tool.description ?? ""];
}

function tail(tool: CorpusTool): string[] {
  return tool.namespace
    ? [tool.namespace.name, tool.namespace.description ?? "", tool.namespace.instructions ?? ""]
    : [];
}

function namesView(tool: CorpusTool): string {
  const parts: string[] = [];
  schemaNames(tool.parameters, parts);
  return joinParts([...header(tool), ...new Set(parts), ...tail(tool)]);
}

function cappedView(tool: CorpusTool): string {
  const parts: string[] = [];
  schemaText(tool.parameters, parts);
  const budget = words(joinParts(parts)).slice(0, PARAM_TOKEN_BUDGET);
  return joinParts([...header(tool), ...budget, ...tail(tool)]);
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

function pairedDelta(a: readonly Row[], b: readonly Row[], k: number, seed = 20261026) {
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

  // --- what the parameter block actually is, in tokens -----------------------
  const params: number[] = [];
  const descriptions: number[] = [];
  const schemaNamesOnly: number[] = [];
  for (const tool of corpus) {
    const all: string[] = [];
    schemaText(tool.parameters, all);
    const solo: string[] = [];
    schemaNames(tool.parameters, solo);
    params.push(words(joinParts(all)).length);
    schemaNamesOnly.push(new Set(solo).size);
    descriptions.push(words(tool.description ?? "").length);
  }
  params.sort((a, b) => a - b);
  descriptions.sort((a, b) => a - b);
  const composition = {
    tools: corpus.length,
    parameter_tokens: {
      p50: percentile(params, 0.5),
      p90: percentile(params, 0.9),
      max: params[params.length - 1],
      total: params.reduce((sum, value) => sum + value, 0),
    },
    description_tokens: {
      p50: percentile(descriptions, 0.5),
      p90: percentile(descriptions, 0.9),
    },
    property_names: {
      p50: percentile(schemaNamesOnly, 0.5),
      p90: percentile(schemaNamesOnly, 0.9),
    },
    note: "parameter_tokens is names + per-property descriptions; property_names is the deduplicated name count",
  };
  console.log(
    `parameter tokens p50=${composition.parameter_tokens.p50} p90=${composition.parameter_tokens.p90} ` +
      `max=${composition.parameter_tokens.max}  description p50=${composition.description_tokens.p50}  ` +
      `names p50=${composition.property_names.p50}`,
  );

  const fullDocs = corpus.map((tool) => ({ id: tool.id, text: buildDocument(tool) }));
  const namesDocs = corpus.map((tool) => ({ id: tool.id, text: namesView(tool) }));
  const cappedDocs = corpus.map((tool) => ({ id: tool.id, text: cappedView(tool) }));

  // The configuration this probe recommends, built the way the extension builds
  // it: one store, one `text` field, two vector fields. If this row does not
  // reproduce `split_20_40_40`, the ablation above is not measuring the code
  // that would ship.
  const productionDocs = corpus.map((tool) => ({
    id: tool.id,
    text: buildDocument(tool),
    names: buildNameDocument(tool),
  }));
  for (const [position, tool] of corpus.entries()) {
    if (productionDocs[position].names !== namesView(tool)) {
      throw new Error(`production names view drifted from the ablation on ${tool.id}`);
    }
  }

  const full = await ZvecToolIndex.openOrBuild(
    fullDocs,
    join(STORE_DIR, "pi-text"),
    join(STORE_DIR, "pi-text.meta.json"),
  );
  const names = await ZvecToolIndex.openOrBuild(
    namesDocs,
    join(STORE_DIR, "pi-params-names"),
    join(STORE_DIR, "pi-params-names.meta.json"),
  );
  const capped = await ZvecToolIndex.openOrBuild(
    cappedDocs,
    join(STORE_DIR, "pi-params-capped"),
    join(STORE_DIR, "pi-params-capped.meta.json"),
  );
  for (const [label, index] of [
    ["full", full],
    ["names", names],
    ["capped", capped],
  ] as const) {
    if (index.isFallback) throw new Error(`${label}: zvec unavailable, refusing to report`);
    console.log(`${label.padEnd(7)} ${index.origin} ${index.buildMs.toFixed(0)}ms`);
  }

  const production = await ZvecToolIndex.openOrBuild(
    productionDocs,
    join(STORE_DIR, "pi-two-views"),
    join(STORE_DIR, "pi-two-views.meta.json"),
  );
  if (production.isFallback || !production.hasNameField) {
    throw new Error("production store did not build with both dense views");
  }
  console.log(
    `${`2views`.padEnd(7)} ${production.origin} ${production.buildMs.toFixed(0)}ms ` +
      `(${productionDocs.length} docs, 2 vector fields)`,
  );

  interface Views {
    query: QueryItem;
    denseFull: SearchHit[];
    denseNames: SearchHit[];
    denseCapped: SearchHit[];
    ftsFull: SearchHit[];
    ftsNames: SearchHit[];
    ftsCapped: SearchHit[];
  }
  const views: Views[] = [];
  for (const query of queries) {
    const [denseFull, denseNames, denseCapped, ftsFull, ftsNames, ftsCapped] = await Promise.all([
      full.searchDense(query.query, POOL),
      names.searchDense(query.query, POOL),
      capped.searchDense(query.query, POOL),
      full.searchLexical(query.query, POOL),
      names.searchLexical(query.query, POOL),
      capped.searchLexical(query.query, POOL),
    ]);
    views.push({
      query,
      denseFull,
      denseNames,
      denseCapped,
      ftsFull,
      ftsNames,
      ftsCapped,
    });
  }

  // Per-channel gold coverage: is a tool ever reached *only* through the
  // per-property description strings? That is the case a name-only index loses.
  const coverage = {
    full: 0,
    names: 0,
    capped: 0,
    names_only: 0,
    names_missed: 0,
    capped_missed: 0,
  };
  for (const view of views) {
    const gold = view.query.expected[0];
    const inFull = view.ftsFull.some((hit) => hit.id === gold);
    const inNames = view.ftsNames.some((hit) => hit.id === gold);
    const inCapped = view.ftsCapped.some((hit) => hit.id === gold);
    if (inFull) coverage.full += 1;
    if (inNames) coverage.names += 1;
    if (inCapped) coverage.capped += 1;
    if (inNames && !inFull) coverage.names_only += 1;
    if (inFull && !inNames) coverage.names_missed += 1;
    if (inFull && !inCapped) coverage.capped_missed += 1;
  }
  console.log(
    `FTS gold in pool  full ${coverage.full}  names ${coverage.names} (only ${coverage.names_only}, ` +
      `lost ${coverage.names_missed})  capped ${coverage.capped} (lost ${coverage.capped_missed})`,
  );

  interface Config {
    id: string;
    label: string;
    lists: (view: Views) => List[];
  }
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
      id: "names_both",
      label: "names-only document, dense + FTS 0.5/0.5",
      lists: (v) => [
        { hits: v.denseNames, weight: 0.5 },
        { hits: v.ftsNames, weight: 0.5 },
      ],
    },
    {
      id: "names_dense",
      label: "dense names-only + FTS full 0.5/0.5",
      lists: (v) => [
        { hits: v.denseNames, weight: 0.5 },
        { hits: v.ftsFull, weight: 0.5 },
      ],
    },
    {
      id: "capped_both",
      label: `capped document (${PARAM_TOKEN_BUDGET} parameter tokens), dense + FTS 0.5/0.5`,
      lists: (v) => [
        { hits: v.denseCapped, weight: 0.5 },
        { hits: v.ftsCapped, weight: 0.5 },
      ],
    },
    {
      id: "capped_dense",
      label: "dense capped + FTS full 0.5/0.5",
      lists: (v) => [
        { hits: v.denseCapped, weight: 0.5 },
        { hits: v.ftsFull, weight: 0.5 },
      ],
    },
    {
      id: "names_capped",
      label: "dense names-only + FTS capped 0.5/0.5",
      lists: (v) => [
        { hits: v.denseNames, weight: 0.5 },
        { hits: v.ftsCapped, weight: 0.5 },
      ],
    },
    {
      id: "split_dense",
      label: "dense full 0.35 + dense names 0.35 + FTS full 0.30",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.35 },
        { hits: v.denseNames, weight: 0.35 },
        { hits: v.ftsFull, weight: 0.3 },
      ],
    },
    // Parity-safe form: both dense views over the same two stores, so the FTS
    // document stays byte-identical to Pi's. The sweep asks whether the gain of
    // `names_dense` survives being an *extra* view instead of a replacement.
    {
      id: "split_30_30_40",
      label: "dense full 0.30 + dense names 0.30 + FTS full 0.40",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.3 },
        { hits: v.denseNames, weight: 0.3 },
        { hits: v.ftsFull, weight: 0.4 },
      ],
    },
    {
      id: "split_40_25_35",
      label: "dense full 0.40 + dense names 0.25 + FTS full 0.35",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.4 },
        { hits: v.denseNames, weight: 0.25 },
        { hits: v.ftsFull, weight: 0.35 },
      ],
    },
    {
      id: "split_25_45_30",
      label: "dense full 0.25 + dense names 0.45 + FTS full 0.30",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.25 },
        { hits: v.denseNames, weight: 0.45 },
        { hits: v.ftsFull, weight: 0.3 },
      ],
    },
    {
      id: "split_20_40_40",
      label: "dense full 0.20 + dense names 0.40 + FTS full 0.40",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.2 },
        { hits: v.denseNames, weight: 0.4 },
        { hits: v.ftsFull, weight: 0.4 },
      ],
    },
    // The best point above sits on the edge of the grid (0.20 is the lowest
    // dense_full weight tried), so the edge has to be probed explicitly: if
    // 0.10 is better than 0.20, the honest statement is "the shipped dense
    // document contributes almost nothing", not "0.20 is optimal".
    {
      id: "split_15_45_40",
      label: "dense full 0.15 + dense names 0.45 + FTS full 0.40",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.15 },
        { hits: v.denseNames, weight: 0.45 },
        { hits: v.ftsFull, weight: 0.4 },
      ],
    },
    {
      id: "split_10_50_40",
      label: "dense full 0.10 + dense names 0.50 + FTS full 0.40",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.1 },
        { hits: v.denseNames, weight: 0.5 },
        { hits: v.ftsFull, weight: 0.4 },
      ],
    },
    {
      id: "split_20_45_35",
      label: "dense full 0.20 + dense names 0.45 + FTS full 0.35",
      lists: (v) => [
        { hits: v.denseFull, weight: 0.2 },
        { hits: v.denseNames, weight: 0.45 },
        { hits: v.ftsFull, weight: 0.35 },
      ],
    },
    {
      id: "dense_full_only",
      label: "dense on the shipped document alone",
      lists: (v) => [{ hits: v.denseFull, weight: 1 }],
    },
    {
      id: "dense_names_only",
      label: "dense on the names-only document alone",
      lists: (v) => [{ hits: v.denseNames, weight: 1 }],
    },
    {
      id: "dense_capped_only",
      label: `dense on the capped document alone (${PARAM_TOKEN_BUDGET} parameter tokens)`,
      lists: (v) => [{ hits: v.denseCapped, weight: 1 }],
    },
    {
      id: "fts_full_only",
      label: "FTS full alone",
      lists: (v) => [{ hits: v.ftsFull, weight: 1 }],
    },
    {
      id: "fts_names_only",
      label: "FTS names-only alone",
      lists: (v) => [{ hits: v.ftsNames, weight: 1 }],
    },
    {
      id: "fts_capped_only",
      label: `FTS capped alone (${PARAM_TOKEN_BUDGET} parameter tokens)`,
      lists: (v) => [{ hits: v.ftsCapped, weight: 1 }],
    },
  ];

  const rowsById = new Map<string, Row[]>();
  const table: Array<Record<string, unknown>> = [];

  // The shipped code path: `search()` over a store with both vector fields and
  // the default 0.20/0.40/0.40. One embedding per query, two ANN lookups.
  const productionRows: Row[] = [];
  for (const query of queries) {
    const started = process.hrtime.bigint();
    const matches = await production.search(query.query, POOL);
    const ms = Number(process.hrtime.bigint() - started) / 1e6;
    productionRows.push({
      id: query.id,
      category: query.category,
      expected: query.expected,
      ranked: matches.slice(0, FINAL_K).map((match) => match.name),
      ms,
    });
  }
  rowsById.set("production", productionRows);
  const productionSummary = summarize(productionRows);
  table.push({
    id: "production",
    label: `one store, text + embedding + names, ${HYBRID_WEIGHTS.dense}/${HYBRID_WEIGHTS.name}/${HYBRID_WEIGHTS.lexical}`,
    summary: productionSummary,
  });
  console.log(
    `${`production`.padEnd(16)} R@1=${(productionSummary.recall_at_1 * 100).toFixed(1)}%  ` +
      `R@4=${(productionSummary.recall_at_4 * 100).toFixed(1)}%  ` +
      `R@8=${(productionSummary.recall_at_8 * 100).toFixed(1)}%  ` +
      `MRR=${productionSummary.mrr_at_8.toFixed(4)}  ` +
      `rank p50=${productionSummary.latency_ms.p50.toFixed(3)}ms p95=${productionSummary.latency_ms.p95.toFixed(3)}ms`,
  );

  for (const config of configs) {
    const rows: Row[] = [];
    for (const view of views) {
      const started = process.hrtime.bigint();
      const fused = fuse(config.lists(view));
      const ranked = [...fused.entries()]
        .sort((a, b) => b[1] - a[1])
        .slice(0, FINAL_K)
        .map(([id]) => id);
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
    table.push({ id: config.id, label: config.label, summary });
    console.log(
      `${config.id.padEnd(16)} R@1=${(summary.recall_at_1 * 100).toFixed(1)}%  ` +
        `R@4=${(summary.recall_at_4 * 100).toFixed(1)}%  ` +
        `R@8=${(summary.recall_at_8 * 100).toFixed(1)}%  ` +
        `MRR=${summary.mrr_at_8.toFixed(4)}  rank p50=${summary.latency_ms.p50.toFixed(3)}ms`,
    );
  }

  const baseline = rowsById.get("shipped")!;
  const paired: Array<Record<string, unknown>> = [];
  console.log("\nvs shipped (pool 64, paired 2000x query bootstrap)");
  for (const id of ["production", ...configs.map((config) => config.id)]) {
    if (id === "shipped") continue;
    const rows = rowsById.get(id)!;
    const d1 = pairedDelta(rows, baseline, 1);
    const d4 = pairedDelta(rows, baseline, 4);
    const d8 = pairedDelta(rows, baseline, 8);
    paired.push({ id, at1: d1, at4: d4, at8: d8 });
    console.log(
      `${id.padEnd(16)} R@1 ${(d1.delta * 100).toFixed(2)}pp ` +
        `[${(d1.ci95[0] * 100).toFixed(2)},${(d1.ci95[1] * 100).toFixed(2)}]  ` +
        `R@4 ${(d4.delta * 100).toFixed(2)}pp ` +
        `[${(d4.ci95[0] * 100).toFixed(2)},${(d4.ci95[1] * 100).toFixed(2)}]  ` +
        `R@8 ${(d8.delta * 100).toFixed(2)}pp [${(d8.ci95[0] * 100).toFixed(2)},${(d8.ci95[1] * 100).toFixed(2)}]`,
    );
  }

  writeFileSync(
    OUT_PATH,
    `${JSON.stringify(
      {
        meta: {
          generated_at: new Date().toISOString(),
          final_k: FINAL_K,
          pool: POOL,
          parameter_token_budget: PARAM_TOKEN_BUDGET,
          views: {
            full: "buildDocument(tool) — Pi's text, names + per-property descriptions",
            names: "name name_words description <property names> namespace",
            capped: `name name_words description <first ${PARAM_TOKEN_BUDGET} parameter tokens> namespace`,
          },
          stores: ["pi-text", "pi-params-names", "pi-params-capped", "pi-two-views"],
          document_composition: composition,
          fts_gold_coverage: coverage,
          production: {
            store: "pi-two-views",
            layout: "one collection, text field + embedding field + names field",
            weights: HYBRID_WEIGHTS,
            note: "measured through ZvecToolIndex.search(), not by fusing the three separate stores",
          },
        },
        configs: table,
        paired_vs_shipped: paired,
      },
      null,
      2,
    )}\n`,
  );
  console.log(`\nwrote ${OUT_PATH}`);
  full.close();
  names.close();
  capped.close();
  production.close();
}

await main();
