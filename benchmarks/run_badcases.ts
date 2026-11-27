/**
 * Why does Recall@8 stop at 90.4%?
 *
 * `run_retrieval.ts` gives the number; `run_rerank.ts` gives the split between
 * "the candidate was never generated" and "the fusion ranked it 9th or worse".
 * Neither keeps the queries, so the failures cannot be read. This probe does
 * exactly one thing: it replays the shipped configuration (hybrid, standard
 * tokenizer, 64 candidates per channel, top 8) and, for every query that
 * misses, records
 *
 *   - the fused top 8 with scores,
 *   - the gold tool's rank in the fused list, and its score gap to rank 8,
 *   - the gold tool's rank in each channel's own 64-candidate list,
 *   - the gold document and the tool that displaced it, so the failure can be
 *     read rather than guessed at,
 *   - how close that displacement is semantically (cosine between the gold
 *     document and the returned one) and lexically (shared content terms), so
 *     "wrong tool" can be separated from "same capability, other name".
 *
 * Run: npx tsx benchmarks/run_badcases.ts
 *      → benchmarks/results/badcases.json
 */
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { buildDocument, type ToolDocumentSource } from "../src/document.ts";
import { defaultEmbed } from "../src/embedder.ts";
import type { ToolDocument } from "../src/signature.ts";
import { ZvecToolIndex } from "../src/zvec-index.ts";
import { requirePiToolSearch } from "./pi-baseline.ts";

const HERE = join(fileURLToPath(import.meta.url), "..");
const CORPUS_PATH = join(HERE, "corpus.json");
const QUERIES_PATH = join(HERE, "queries.json");
const STORE_DIR = join(HERE, ".zvec-index");
const STORE_NAME = "pi-text";
const OUT_PATH = join(HERE, "results", "badcases.json");

/** The shipped result count (`PI_TOOLS_SEARCH_LIMIT`). */
const FINAL_K = 8;
/** The shipped per-channel candidate pool (`CANDIDATE_POOL` in src/index.ts). */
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

type Bucket = "hit" | "not_in_pool" | "fusion_demoted" | "both_channels_low";

/**
 * Why a query missed, assigned in this order so the four counts are a partition
 * of the misses rather than overlapping labels:
 *
 * 1. `weather_family` — the gold is one of the 23 tools that mention "weather".
 *    Every query in that family is answerable by any of them; the label is the
 *    only thing that separates them, and it is not in the query.
 * 2. `transport_tool` — the gold describes a channel (run this command, send an
 *    HTTP GET, hand the question to a human), not a task. The query always
 *    describes the payload, so no retriever can point at it.
 * 3. `same_capability` — the tool that took the slot is the same capability
 *    under another name (shares a name token, or its document is within 0.6
 *    cosine of the gold's). An agent handed the sibling is not worse off.
 * 4. `unrelated_tool` — none of the above: a genuinely different tool won.
 */
type Cause = "weather_family" | "transport_tool" | "same_capability" | "unrelated_tool";

interface MissRow {
  id: string;
  category: string;
  query: string;
  gold: string;
  /** 1-based rank in the fused list, or null when outside the 64-candidate result. */
  fusedRank: number | null;
  /** Gold score minus the score of the 8th result (negative = just below the cut). */
  scoreGapToCut: number | null;
  /** 1-based rank inside each channel's own 64-candidate list, null when absent. */
  denseRank: number | null;
  lexicalRank: number | null;
  bucket: Bucket;
  /** 1-based rank in the installed Pi's top 8, or null when Pi also missed it. */
  piRank: number | null;
  /** Ordered attribution of the miss, see `Cause`. */
  cause: Cause;
  /** Tools that displaced the gold, best first, with their rank in each channel. */
  fusedTop: Array<{
    name: string;
    score: number;
    description: string;
    denseRank: number | null;
    lexicalRank: number | null;
  }>;
  /** Raw score span of each channel's 64 hits, i.e. what min-max stretches to [0,1]. */
  denseRange: [number, number] | null;
  lexicalRange: [number, number] | null;
  goldDescription: string;
  /** Fused top-1 description, so a sibling can be recognised without a second lookup. */
  rivalDescription: string;
  /** Cosine between the gold document and the returned top-1 (unit vectors: a dot product). */
  rivalCosine: number;
  /** Best cosine across the returned top-8: how close the best available answer was. */
  bestRivalCosine: number;
}

function readJson<T>(path: string): T {
  return JSON.parse(readFileSync(path, "utf8")) as T;
}

function rankOf(list: readonly string[], id: string): number | null {
  const at = list.indexOf(id);
  return at === -1 ? null : at + 1;
}

function percentile(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return 0;
  const position = (sorted.length - 1) * q;
  const low = Math.floor(position);
  const high = Math.ceil(position);
  if (low === high) return sorted[low];
  return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
}

const corpus = readJson<CorpusTool[]>(CORPUS_PATH);
const queries = readJson<QueryItem[]>(QUERIES_PATH);
const byId = new Map(corpus.map((tool) => [tool.id, tool]));

const documents: ToolDocument[] = corpus.map((tool) => ({
  id: tool.id,
  text: buildDocument(tool),
}));
const index = await ZvecToolIndex.openOrBuild(
  documents,
  join(STORE_DIR, STORE_NAME),
  join(STORE_DIR, `${STORE_NAME}.meta.json`),
);
if (index.isFallback) throw new Error("zvec unavailable; this probe needs the real index");
console.error(`index ${index.origin} in ${Math.round(index.buildMs)} ms`);

const describe = (id: string): string => byId.get(id)?.description ?? "";

// The installed Pi, imported whole, so every miss can be checked against the
// baseline in the same run: "do we miss something the baseline finds?"
const piModule = (await import(pathToFileURL(requirePiToolSearch()).href)) as {
  createToolSearchDocument: (
    tool: CorpusTool,
    namespace?: unknown,
  ) => { name: string; text: string };
  Bm25Ranker: new () => {
    rank: (q: string, docs: { name: string; text: string }[], limit: number) => { name: string }[];
  };
};
const piRanker = new piModule.Bm25Ranker();
const piDocs = corpus.map((tool) => ({
  name: tool.id,
  text: piModule.createToolSearchDocument(tool, tool.namespace).text,
}));
const piTop = (query: string): string[] =>
  piRanker.rank(query, piDocs, FINAL_K).map((hit) => hit.name);

/** Name tokens, minus the words every tool name shares. */
const NAME_STOP = new Set([
  "get",
  "api",
  "data",
  "list",
  "find",
  "fetch",
  "create",
  "update",
  "delete",
  "info",
  "information",
  "search",
  "query",
  "name",
  "tool",
  "model",
  "single",
  "retrieve",
  "retrieves",
  "using",
]);
const nameTokens = (name: string): Set<string> =>
  new Set(
    name
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter((token) => token.length > 3 && !NAME_STOP.has(token)),
  );
const nameTokensById = new Map(corpus.map((tool) => [tool.id, nameTokens(tool.name)]));

function sameCapability(gold: string, rival: string): boolean {
  const left = nameTokensById.get(gold);
  const right = nameTokensById.get(rival);
  if (left === undefined || right === undefined) return false;
  for (const token of left) if (right.has(token)) return true;
  return false;
}

/** Descriptions of a transport, not of a task. */
const TRANSPORT_TOOLS = new Set([
  "cmd_controller_execute",
  "answer_question",
  "requests_get",
  "search_web_tool",
  "HNA_WQA_search",
  "record",
  "process_data",
  "extract_parameters_v1",
]);

const misses: MissRow[] = [];
const buckets: Record<Bucket, number> = {
  hit: 0,
  not_in_pool: 0,
  fusion_demoted: 0,
  both_channels_low: 0,
};
const ranksWhenDemoted: number[] = [];
const gapsWhenDemoted: number[] = [];
const byCategory: Record<
  string,
  { total: number; hit: number; not_in_pool: number; demoted: number; low: number }
> = {};
/** Fused order for every query, so the cluster tables below need no second pass. */
const fusedById = new Map<string, string[]>();

for (const item of queries) {
  const gold = item.expected[0];
  // `searchWith` returns the fused list with scores; the extension ships the
  // weighted sum at 0.5/0.5, which is also the default here.
  const fused = await index.searchWith(item.query, POOL);
  const fusedIds = fused.map((hit) => hit.name);
  fusedById.set(item.id, fusedIds);
  const fusedRank = rankOf(fusedIds, gold);
  const denseHits = await index.searchDense(item.query, POOL);
  const lexicalHits = await index.searchLexical(item.query, POOL);
  const dense = denseHits.map((hit) => hit.id);
  const lexical = lexicalHits.map((hit) => hit.id);
  const denseRank = rankOf(dense, gold);
  const lexicalRank = rankOf(lexical, gold);
  const piRank = rankOf(piTop(item.query), gold);
  const span = (hits: readonly { score: number }[]): [number, number] | null =>
    hits.length === 0
      ? null
      : [
          Number(Math.min(...hits.map((hit) => hit.score)).toFixed(6)),
          Number(Math.max(...hits.map((hit) => hit.score)).toFixed(6)),
        ];

  const stats = (byCategory[item.category] ??= {
    total: 0,
    hit: 0,
    not_in_pool: 0,
    demoted: 0,
    low: 0,
  });
  stats.total += 1;

  if (fusedRank !== null && fusedRank <= FINAL_K) {
    buckets.hit += 1;
    stats.hit += 1;
    continue;
  }

  const bestChannelRank = Math.min(denseRank ?? Infinity, lexicalRank ?? Infinity);
  let bucket: Bucket;
  if (bestChannelRank === Infinity) {
    bucket = "not_in_pool";
    stats.not_in_pool += 1;
  } else if (bestChannelRank <= FINAL_K) {
    bucket = "fusion_demoted";
    stats.demoted += 1;
  } else {
    bucket = "both_channels_low";
    stats.low += 1;
  }
  buckets[bucket] += 1;

  const cut = fused[FINAL_K - 1];
  const goldScore = fusedRank === null ? null : (fused[fusedRank - 1]?.score ?? null);
  const scoreGapToCut =
    goldScore !== null && cut !== undefined ? Number((goldScore - cut.score).toFixed(6)) : null;
  if (bucket === "fusion_demoted" && fusedRank !== null) {
    ranksWhenDemoted.push(fusedRank);
    if (scoreGapToCut !== null) gapsWhenDemoted.push(scoreGapToCut);
  }

  misses.push({
    id: item.id,
    category: item.category,
    query: item.query,
    gold,
    fusedRank,
    scoreGapToCut,
    denseRank,
    lexicalRank,
    bucket,
    piRank,
    cause: "unrelated_tool",
    fusedTop: fused.slice(0, FINAL_K).map((hit) => ({
      name: hit.name,
      score: Number(hit.score.toFixed(6)),
      description: describe(hit.name),
      denseRank: rankOf(dense, hit.name),
      lexicalRank: rankOf(lexical, hit.name),
    })),
    denseRange: span(denseHits),
    lexicalRange: span(lexicalHits),
    goldDescription: describe(gold),
    rivalDescription: describe(fused[0]?.name ?? ""),
    rivalCosine: 0,
    bestRivalCosine: 0,
  });
}

// --- how close is the displacement? ---------------------------------------
// A "miss" that returns a tool whose document is near-identical to the gold one
// is a labelling problem, not a retrieval one. Cosine needs the real model, so
// it is computed here rather than inside the loop above.
const docCache = new Map<string, string>();
function docText(id: string): string {
  const cached = docCache.get(id);
  if (cached !== undefined) return cached;
  const tool = byId.get(id);
  const text = tool ? buildDocument(tool) : id;
  docCache.set(id, text);
  return text;
}

for (const row of misses) {
  const rivals = row.fusedTop.map((hit) => hit.name);
  const vectors = await defaultEmbed()([docText(row.gold), ...rivals.map(docText)]);
  const [goldVector, ...rivalVectors] = vectors;
  const cosines = rivalVectors.map((vector) =>
    Number(vector.reduce((sum, value, index) => sum + value * goldVector[index], 0).toFixed(4)),
  );
  row.rivalCosine = cosines[0] ?? 0;
  row.bestRivalCosine = cosines.length === 0 ? 0 : Math.max(...cosines);
}

ranksWhenDemoted.sort((a, b) => a - b);
const rivalCosines = misses.map((row) => row.rivalCosine).sort((a, b) => a - b);
const bestRivalCosines = misses.map((row) => row.bestRivalCosine).sort((a, b) => a - b);

// --- where the misses concentrate -----------------------------------------
// Two independent ways of asking "is this failure even answerable?":
//   (1) a capability cluster — many tools that all claim the same job, so the
//       label is arbitrary unless the query names the provider;
//   (2) near-identical descriptions — same thing, measured instead of guessed.
// Both are computed from corpus.json, so they do not depend on the retriever.
function contentTerms(text: string): Set<string> {
  const terms = text
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((term) => term.length > 2);
  return new Set(terms);
}

const termsById = new Map(corpus.map((tool) => [tool.id, contentTerms(tool.description)]));

function jaccard(a: string, b: string): number {
  const left = termsById.get(a) ?? new Set<string>();
  const right = termsById.get(b) ?? new Set<string>();
  if (left.size === 0 || right.size === 0) return 0;
  let shared = 0;
  for (const term of left) if (right.has(term)) shared += 1;
  return shared / (left.size + right.size - shared);
}

function duplicateCount(id: string): number {
  let count = 0;
  for (const other of termsById.keys()) {
    if (other === id) continue;
    if (jaccard(id, other) >= 0.4) count += 1;
  }
  return count;
}

const duplicateBuckets: Record<string, { queries: number; at4: number; at8: number }> = {
  "0 siblings": { queries: 0, at4: 0, at8: 0 },
  "1 sibling": { queries: 0, at4: 0, at8: 0 },
  "2+ siblings": { queries: 0, at4: 0, at8: 0 },
};
for (const item of queries) {
  const gold = item.expected[0];
  const siblings = duplicateCount(gold);
  const key = siblings === 0 ? "0 siblings" : siblings === 1 ? "1 sibling" : "2+ siblings";
  const bucket = duplicateBuckets[key];
  const ranked = fusedById.get(item.id) ?? [];
  bucket.queries += 1;
  bucket.at4 += ranked.slice(0, 4).includes(gold) ? 1 : 0;
  bucket.at8 += ranked.slice(0, FINAL_K).includes(gold) ? 1 : 0;
}

/** "Weather" as a capability, not as a word: name or description mentions it. */
const WEATHER = /weather/i;
const weatherIds = new Set(
  corpus.filter((tool) => WEATHER.test(`${tool.name} ${tool.description}`)).map((tool) => tool.id),
);
const weatherQueries = queries.filter((item) => weatherIds.has(item.expected[0]));
const weatherHits = (k: number): number =>
  weatherQueries.filter((item) =>
    (fusedById.get(item.id) ?? []).slice(0, k).includes(item.expected[0]),
  ).length;

// The same queries against the installed Pi, so the cluster's gap to the
// baseline is measured here rather than typed into the report by hand.
const piWeatherHits = (k: number): number =>
  weatherQueries.filter((item) => piTop(item.query).slice(0, k).includes(item.expected[0])).length;

const weather = {
  tools: weatherIds.size,
  queries: weatherQueries.length,
  at1: weatherHits(1),
  at4: weatherHits(4),
  at8: weatherHits(FINAL_K),
  misses: weatherQueries.length - weatherHits(FINAL_K),
  pi_baseline: {
    ranker: "imported Bm25Ranker (installed Pi)",
    documents: "imported createToolSearchDocument (installed Pi)",
    at1: piWeatherHits(1),
    at4: piWeatherHits(4),
    at8: piWeatherHits(FINAL_K),
  },
  without_cluster: {
    queries: queries.length - weatherQueries.length,
    recall_at_8: Number(
      ((buckets.hit - weatherHits(FINAL_K)) / (queries.length - weatherQueries.length)).toFixed(4),
    ),
  },
};

// --- why the 154 misses miss ----------------------------------------------
// Order matters: the four counts below are a partition of the misses, assigned
// by the first rule that fires (see `Cause`).
const causes: Record<Cause, number> = {
  weather_family: 0,
  transport_tool: 0,
  same_capability: 0,
  unrelated_tool: 0,
};
for (const row of misses) {
  const rival = row.fusedTop[0]?.name ?? "";
  let cause: Cause;
  if (weatherIds.has(row.gold)) cause = "weather_family";
  else if (TRANSPORT_TOOLS.has(row.gold)) cause = "transport_tool";
  else if (sameCapability(row.gold, rival) || row.bestRivalCosine >= 0.6) cause = "same_capability";
  else cause = "unrelated_tool";
  row.cause = cause;
  causes[cause] += 1;
}

// Every query, both rankers: how much of the residual is ours alone?
const vsBaseline = { both_hit: 0, extension_only: 0, baseline_only: 0, both_missed: 0 };
for (const item of queries) {
  const gold = item.expected[0];
  const ours = (fusedById.get(item.id) ?? []).slice(0, FINAL_K).includes(gold);
  const theirs = piTop(item.query).includes(gold);
  if (ours && theirs) vsBaseline.both_hit += 1;
  else if (ours) vsBaseline.extension_only += 1;
  else if (theirs) vsBaseline.baseline_only += 1;
  else vsBaseline.both_missed += 1;
}

// The gold's rank inside the candidate lists is the ceiling on any reranker:
// this is what an oracle over the same two lists would score.
const recoverable = misses.filter(
  (row) => row.denseRank !== null || row.lexicalRank !== null,
).length;

const summary = {
  meta: {
    generated_at: new Date().toISOString(),
    corpus_tools: corpus.length,
    queries: queries.length,
    final_k: FINAL_K,
    candidate_pool: POOL,
    fusion: "weighted 0.5/0.5",
    tokenizer: "standard",
  },
  buckets: {
    ...buckets,
    recall_at_8: Number((buckets.hit / queries.length).toFixed(4)),
    misses: queries.length - buckets.hit,
    demoted_rank_p50: percentile(ranksWhenDemoted, 0.5),
    demoted_rank_p90: percentile(ranksWhenDemoted, 0.9),
    demoted_within_12: ranksWhenDemoted.filter((rank) => rank <= 12).length,
    demoted_score_gap_p50: Number(percentile(gapsWhenDemoted, 0.5).toFixed(4)),
    rival_cosine_p50: Number(percentile(rivalCosines, 0.5).toFixed(4)),
    rival_cosine_ge_090: rivalCosines.filter((value) => value >= 0.9).length,
    best_rival_cosine_p50: Number(percentile(bestRivalCosines, 0.5).toFixed(4)),
    best_rival_cosine_ge_090: bestRivalCosines.filter((value) => value >= 0.9).length,
    oracle_over_both_64_lists: Number(((buckets.hit + recoverable) / queries.length).toFixed(4)),
  },
  duplicate_descriptions: duplicateBuckets,
  weather_cluster: weather,
  causes: {
    ...causes,
    misses: misses.length,
  },
  vs_baseline: vsBaseline,
  by_category: byCategory,
  misses,
};

writeFileSync(OUT_PATH, `${JSON.stringify(summary, null, 2)}\n`);
console.log(JSON.stringify(summary.buckets, null, 2));
console.log(JSON.stringify(summary.duplicate_descriptions, null, 2));
console.log(JSON.stringify(summary.weather_cluster, null, 2));
console.log(JSON.stringify({ causes: summary.causes, vs_baseline: summary.vs_baseline }, null, 2));
console.log(`→ ${OUT_PATH}`);
index.close();
