/**
 * Does the client-side fusion rank like zvec's own `weighted` reranker — and
 * does `multiQuerySync` survive `process.exit()`?
 *
 * `src/zvec-index.ts` merges its lists in TypeScript rather than handing the
 * sub-queries to `multiQuerySync`. The reasons that cannot be argued away are
 * functional: the extension needs each list's raw hits to renormalize the
 * weights over the lists that actually returned something, to degrade to
 * dense-only, and to run the per-channel ablations. What it must not do is
 * silently rank differently from the engine it is replacing, so this probe
 * measures the difference instead of asserting an equivalence.
 *
 * The two are not the same function. zvec normalizes each list analytically
 * (`src/db/reranker/reranker.cc`: FTS → `2·atan(s)/π`, COSINE → `1 − s/2`) and
 * multiplies the weights as given; `src/fusion.ts` min-max normalizes each list
 * over its candidate pool and renormalizes the weights over the non-empty
 * lists. Agreement is therefore an empirical question, asked here per candidate
 * pool and per store layout (three lists as shipped, two lists without the
 * property-name view).
 *
 * Both sides need a store and one directory holds one lock, so the native side
 * gets a second byte-identical copy of the same corpus, opened with `ZVecOpen`
 * once the shadow index has released it.
 *
 * The run ends in `process.exit(0)` with every handle still open and the
 * embedder loaded. That is deliberate: it is the teardown probe for the abort
 * `src/zvec-index.ts` used to attribute to `multiQuerySync`. A SIGABRT (134)
 * here would mean the old claim was right after all.
 *
 * Run: npx tsx benchmarks/run_native_rerank.ts
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ZVecOpen } from "@zvec/zvec";
import { buildDocument, buildNameDocument, type ToolDocumentSource } from "../src/document.ts";
import { createEmbed, defaultSpec } from "../src/embedder.ts";
import { type ToolDocument } from "../src/signature.ts";
import { ZvecToolIndex } from "../src/zvec-index.ts";

const HERE = join(fileURLToPath(import.meta.url), "..");
const CORPUS_PATH = join(HERE, "corpus.json");
const QUERIES_PATH = join(HERE, "queries.json");
const STORE_DIR = join(HERE, ".zvec-index");
const RESULTS_DIR = join(HERE, "results");
const RESULTS_PATH = join(RESULTS_DIR, process.env.BENCH_OUT ?? "native_rerank_results.json");

const FINAL_K = 8;
/** A smoke knob, not a shortcut: the first questions in file order are easy. */
const LIMIT = Number(process.env.BENCH_LIMIT ?? 200);
const POOLS = (process.env.POOLS ?? "10,64")
  .split(",")
  .map((pool) => Number(pool.trim()))
  .filter((pool) => Number.isFinite(pool) && pool > 0);
/** `two` is the shipped three-list store, `one` the two-list store without it. */
const VIEWS = (process.env.VIEWS ?? "two,one").split(",").map((view) => view.trim());
const MISMATCH_SAMPLES = 4;

type ZvecCollection = ReturnType<typeof ZVecOpen>;
type SubQuery = Parameters<ZvecCollection["multiQuerySync"]>[0]["queries"][number];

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
}

interface Run {
  view: string;
  pool: number;
  queries: number;
  weights: Record<string, number>;
  top1_agree: number;
  set4_agree: number;
  set8_agree: number;
  exact_order_agree: number;
  mismatch_samples: Array<{ query: string; category: string; client: string[]; native: string[] }>;
}

function sameSet(left: readonly string[], right: readonly string[]): boolean {
  if (left.length !== right.length) return false;
  const sortedRight = [...right].sort();
  return [...left].sort().every((id, position) => id === sortedRight[position]);
}

function sameOrder(left: readonly string[], right: readonly string[]): boolean {
  return left.length === right.length && left.every((id, position) => id === right[position]);
}

function ratio(count: number, total: number): number {
  return total === 0 ? 0 : count / total;
}

function percent(count: number, total: number): string {
  return `${(100 * ratio(count, total)).toFixed(1)}%`;
}

function zvecVersion(): string {
  try {
    const manifest = join(HERE, "..", "node_modules", "@zvec", "zvec", "package.json");
    return (
      (JSON.parse(readFileSync(manifest, "utf8")) as { version?: string }).version ?? "unknown"
    );
  } catch {
    return "unknown";
  }
}

async function main() {
  if (!existsSync(CORPUS_PATH) || !existsSync(QUERIES_PATH)) {
    throw new Error("run export_dataset.py first: corpus.json / queries.json are missing");
  }
  if (POOLS.length === 0 || VIEWS.length === 0) {
    throw new Error("POOLS and VIEWS must each name at least one value");
  }
  const corpus = JSON.parse(readFileSync(CORPUS_PATH, "utf8")) as CorpusTool[];
  const queries = (JSON.parse(readFileSync(QUERIES_PATH, "utf8")) as QueryItem[]).slice(0, LIMIT);
  const spec = defaultSpec();
  const embed = createEmbed(spec);
  // `queryDense` embeds `queryPrefix + query`; the native side has to ask for
  // exactly that vector or the two paths are not ranking the same query.
  const queryVector = async (query: string): Promise<number[]> =>
    (await embed([spec.queryPrefix + query]))[0];

  const documentsFor = (view: string): ToolDocument[] =>
    corpus.map((tool) => ({
      id: tool.id,
      text: buildDocument(tool),
      ...(view === "two" ? { names: buildNameDocument(tool) } : {}),
    }));

  const runs: Run[] = [];
  for (const view of VIEWS) {
    const label = `native-rerank-${view}`;
    const documents = documentsFor(view);
    const client = await ZvecToolIndex.openOrBuild(
      documents,
      join(STORE_DIR, label),
      join(STORE_DIR, `${label}.meta.json`),
    );
    if (client.isFallback) {
      throw new Error(`${label}: zvec unavailable, refusing to report a BM25 fallback`);
    }
    const shadowLabel = `${label}-shadow`;
    const shadow = await ZvecToolIndex.openOrBuild(
      documents,
      join(STORE_DIR, shadowLabel),
      join(STORE_DIR, `${shadowLabel}.meta.json`),
    );
    shadow.close();
    const native = ZVecOpen(join(STORE_DIR, shadowLabel));

    const weights = client.weights;
    const nativeWeights =
      view === "two"
        ? [weights.dense, weights.name, weights.lexical]
        : [weights.dense, weights.lexical];
    // `numCandidates` is the sub-query's candidate pool; a sub-query has no
    // `topk` of its own, and omitting it leaves every sub-query at the binding
    // default `max(topk, 10)` no matter how wide the client side went.
    const subQueries = (vector: number[], query: string, pool: number): SubQuery[] => [
      { fieldName: "embedding", vector, numCandidates: pool },
      ...(view === "two" ? [{ fieldName: "names", vector, numCandidates: pool }] : []),
      { fieldName: "text", fts: { matchString: query }, numCandidates: pool },
    ];
    console.log(
      `\n${label}: origin=${client.origin} build=${client.buildMs.toFixed(0)}ms ` +
        `weights=${JSON.stringify(weights)}`,
    );

    for (const pool of POOLS) {
      let top1 = 0;
      let set4 = 0;
      let set8 = 0;
      let exact = 0;
      const samples: Run["mismatch_samples"] = [];
      for (const item of queries) {
        const vector = await queryVector(item.query);
        const mine = (await client.search(item.query, pool))
          .slice(0, FINAL_K)
          .map((match) => match.name);
        const theirs = native
          .multiQuerySync({
            queries: subQueries(vector, item.query, pool),
            topk: FINAL_K,
            rerank: { type: "weighted", weights: nativeWeights },
          })
          .map((doc) => String(doc.id));
        if (mine[0] === theirs[0]) top1++;
        if (sameSet(mine.slice(0, 4), theirs.slice(0, 4))) set4++;
        if (sameSet(mine, theirs)) set8++;
        if (sameOrder(mine, theirs)) exact++;
        else if (samples.length < MISMATCH_SAMPLES) {
          samples.push({
            query: item.query,
            category: item.category,
            client: mine,
            native: theirs,
          });
        }
      }
      runs.push({
        view,
        pool,
        queries: queries.length,
        weights: { ...weights },
        top1_agree: ratio(top1, queries.length),
        set4_agree: ratio(set4, queries.length),
        set8_agree: ratio(set8, queries.length),
        exact_order_agree: ratio(exact, queries.length),
        mismatch_samples: samples,
      });
      console.log(
        `  pool ${String(pool).padStart(3)}  top1 ${percent(top1, queries.length)}  ` +
          `set@4 ${percent(set4, queries.length)}  set@8 ${percent(set8, queries.length)}  ` +
          `same order ${percent(exact, queries.length)}`,
      );
    }
    // Neither `client` nor `native` is closed: see the docblock. The point of
    // the final `process.exit` is to tear the process down with both alive.
  }

  mkdirSync(RESULTS_DIR, { recursive: true });
  const results = {
    meta: {
      generated_at: new Date().toISOString(),
      script: "benchmarks/run_native_rerank.ts",
      model: spec.id,
      query_prefix: spec.queryPrefix,
      zvec: zvecVersion(),
      node: process.version,
      platform: `${process.platform}-${process.arch}`,
      final_k: FINAL_K,
      pools: POOLS,
      views: VIEWS,
      note:
        "Agreement between src/fusion.ts (min-max per list, weights renormalized over " +
        "non-empty lists) and zvec's native weighted reranker (analytic normalization, " +
        "weights as given) over identical candidate pools. A measurement, not an " +
        "equivalence claim.",
    },
    runs,
  };
  writeFileSync(RESULTS_PATH, `${JSON.stringify(results, null, 2)}\n`);
  console.log(`\n→ ${RESULTS_PATH}`);
  console.log("exiting with every handle open and the embedder loaded");
  process.exit(0);
}

await main();
