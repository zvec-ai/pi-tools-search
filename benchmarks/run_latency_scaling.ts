/**
 * Selection latency as the tool corpus grows, the second axis of this
 * repository's benchmark (10 → 1000 tools).
 *
 * Both rankers are measured over the *same* corpus subset and the *same*
 * queries; every zvec measurement includes the query embedding, because that
 * is what a `tool_search` call actually costs. The zvec side asks for as many
 * candidates as the extension ships (`CANDIDATE_POOL` in `src/index.ts`), not
 * for 8, because the pool is what the latency pays for. Both zvec layouts are
 * measured: one dense field (`PI_TOOLS_SEARCH_NAME_VIEW=0`) and the shipped two, since the
 * second view costs an extra ANN lookup on every query.
 *
 * Run: npx tsx benchmarks/run_latency_scaling.ts
 */
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { buildDocument, buildNameDocument, type ToolDocumentSource } from "../src/document.ts";
import { ZvecToolIndex } from "../src/zvec-index.ts";
import { requirePiToolSearch } from "./pi-baseline.ts";

const HERE = join(fileURLToPath(import.meta.url), "..");
const STORE_DIR = join(HERE, ".zvec-index", "scaling");
const OUT = join(HERE, "results", "latency_scaling.json");
const SIZES = [10, 50, 100, 200, 500, 1094];
const QUERIES_PER_SIZE = 200;
const SEED = 20261023;
/** Mirrors `CANDIDATE_POOL` in `src/index.ts`: the shipped per-channel pool. */
const CANDIDATE_POOL = 64;
/** Pi's real `Bm25Ranker` is the baseline here; there is no meaningful run without it. */
const PI_TOOL_JS = requirePiToolSearch();

interface CorpusTool extends ToolDocumentSource {
  id: string;
  name: string;
  description: string;
}

interface QueryItem {
  id: string;
  query: string;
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

function percentile(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return 0;
  const position = (sorted.length - 1) * q;
  const low = Math.floor(position);
  const high = Math.ceil(position);
  if (low === high) return sorted[low];
  return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
}

function shuffle<T>(items: T[], random: () => number): T[] {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

async function main() {
  const corpus = JSON.parse(readFileSync(join(HERE, "corpus.json"), "utf8")) as CorpusTool[];
  const queries = JSON.parse(readFileSync(join(HERE, "queries.json"), "utf8")) as QueryItem[];

  const piModule = (await import(pathToFileURL(PI_TOOL_JS).href)) as {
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
  const bm25 = new piModule.Bm25Ranker();

  const random = mulberry32(SEED);
  const sample = shuffle([...queries], random).slice(0, QUERIES_PER_SIZE);
  mkdirSync(STORE_DIR, { recursive: true });
  rmSync(STORE_DIR, { recursive: true, force: true });
  mkdirSync(STORE_DIR, { recursive: true });

  const rows = [];
  for (const size of SIZES) {
    const tools = shuffle([...corpus], mulberry32(SEED + size)).slice(0, size);
    const documents = tools.map((tool) => ({ id: tool.id, text: buildDocument(tool) }));
    // Pi ranks its own text, which has no tool name in it: 1.5.0 weights a
    // separate name field 3x, so putting the name here too would double-count.
    const named = tools.map((tool) => ({
      name: tool.id,
      text: piModule.createToolSearchDocument(tool, tool.namespace).text,
    }));

    // BM25 first, on a cold cache: Pi re-tokenizes the corpus per call.
    const bm25Latencies: number[] = [];
    for (const item of sample) {
      const started = process.hrtime.bigint();
      bm25.rank(item.query, named, 8);
      bm25Latencies.push(Number(process.hrtime.bigint() - started) / 1e6);
    }

    const index = await ZvecToolIndex.openOrBuild(
      documents,
      join(STORE_DIR, `size-${size}`),
      join(STORE_DIR, `size-${size}.meta.json`),
    );
    if (index.isFallback) throw new Error(`index fallback at size ${size}`);
    await index.search(sample[0].query, 8); // warm the model, not the cache

    const hybridLatencies: number[] = [];
    for (const item of sample) {
      const started = process.hrtime.bigint();
      await index.search(item.query, CANDIDATE_POOL);
      hybridLatencies.push(Number(process.hrtime.bigint() - started) / 1e6);
    }
    const singleBuildMs = index.buildMs;
    index.close();

    // The shipped layout: the same documents plus `buildNameDocument` as a second
    // vector field, so this row is what a `tool_search` call pays today.
    const twoViews = await ZvecToolIndex.openOrBuild(
      documents.map((doc, position) => ({ ...doc, names: buildNameDocument(tools[position]) })),
      join(STORE_DIR, `size-${size}-2v`),
      join(STORE_DIR, `size-${size}-2v.meta.json`),
    );
    if (twoViews.isFallback || !twoViews.hasNameField) {
      throw new Error(`two-view index did not build at size ${size}`);
    }
    await twoViews.search(sample[0].query, 8);

    const twoViewLatencies: number[] = [];
    for (const item of sample) {
      const started = process.hrtime.bigint();
      await twoViews.search(item.query, CANDIDATE_POOL);
      twoViewLatencies.push(Number(process.hrtime.bigint() - started) / 1e6);
    }
    const twoViewBuildMs = twoViews.buildMs;
    twoViews.close();

    bm25Latencies.sort((a, b) => a - b);
    hybridLatencies.sort((a, b) => a - b);
    twoViewLatencies.sort((a, b) => a - b);
    const row = {
      tools: size,
      queries: sample.length,
      bm25_pi: { p50: percentile(bm25Latencies, 0.5), p95: percentile(bm25Latencies, 0.95) },
      zvec_hybrid: {
        p50: percentile(hybridLatencies, 0.5),
        p95: percentile(hybridLatencies, 0.95),
        build_ms: singleBuildMs,
      },
      zvec_hybrid_two_views: {
        p50: percentile(twoViewLatencies, 0.5),
        p95: percentile(twoViewLatencies, 0.95),
        build_ms: twoViewBuildMs,
      },
    };
    rows.push(row);
    console.log(
      `${String(size).padStart(5)} tools  bm25 p50 ${row.bm25_pi.p50.toFixed(2)}ms p95 ${row.bm25_pi.p95.toFixed(2)}ms` +
        `  |  1-view p50 ${row.zvec_hybrid.p50.toFixed(2)}ms p95 ${row.zvec_hybrid.p95.toFixed(2)}ms` +
        `  |  2-view p50 ${row.zvec_hybrid_two_views.p50.toFixed(2)}ms p95 ${row.zvec_hybrid_two_views.p95.toFixed(2)}ms` +
        `  (build ${(singleBuildMs / 1000).toFixed(1)}s / ${(twoViewBuildMs / 1000).toFixed(1)}s)`,
    );
  }

  mkdirSync(join(HERE, "results"), { recursive: true });
  writeFileSync(
    OUT,
    JSON.stringify(
      {
        meta: {
          generated_at: new Date().toISOString(),
          embed_model: process.env.EMBED_MODEL ?? "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
          limit: 8,
          candidate_pool: CANDIDATE_POOL,
          queries_per_size: QUERIES_PER_SIZE,
          note: "zvec latency includes the query embedding and the shipped 64-candidate pool; bm25 latency is a full corpus re-tokenization per call",
          views:
            "zvec_hybrid = one dense field (PI_TOOLS_SEARCH_NAME_VIEW=0), zvec_hybrid_two_views = the shipped default",
        },
        rows,
      },
      null,
      2,
    ),
  );
  console.log(`\nwrote ${OUT}`);
}

main().then(
  () => process.exit(0),
  (error) => {
    console.error(error);
    process.exit(1);
  },
);
