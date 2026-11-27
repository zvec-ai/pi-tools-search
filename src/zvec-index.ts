/**
 * zvec index over tool documents: one collection, two dense vector fields and a
 * full-text index over the same document text.
 *
 *   embedding → the configured embedder's vector over the full document
 *   names     → the same embedder over that document with per-property
 *               `description` sentences removed (`buildNameDocument`)
 *   text      → the document text, ranked by zvec's native BM25 (FTS index)
 *
 * Both vectors live in one collection over one copy of the text, so the second
 * view costs one extra ANN lookup and one extra embedding per document — not a
 * second store and not a second query embedding.
 *
 * The lexical channel used to be a hand-rolled TF-IDF sparse vector: this
 * extension owned the vocabulary, the IDF table and the weighting, and a
 * corpus change rebuilt all of it. zvec 0.8 ships an FTS index that keeps
 * those statistics itself (`zvec::fts::BM25Scorer`, segment-level total_docs
 * and total_tokens) and offers a stemmer, so the vocabulary is gone and the
 * main thing left on this side is the fusion.
 *
 * Fusion is a weighted sum over min-max normalized scores. With the second
 * dense view it is 0.20 / 0.40 / 0.40 (full / property names / lexical), which
 * buys +2.1pp R@1 and +1.7pp R@4 over 0.5/0.5 on the BFCL corpus without
 * giving up R@8; a store built without that view keeps 0.5/0.5 unchanged, so
 * the historical benchmark numbers still reproduce. See `benchmarks/REPORT.md`
 * §5.2 for the ablation behind the split. RRF stays available through
 * `searchWith(..., { fusion: "rrf" })`.
 *
 * The merge runs client-side over separate querySync calls rather than through
 * multiQuerySync, and the reason is not the arithmetic: multiQuerySync hands
 * back one merged list, while four things here need the lists before they are
 * merged. `fuseLists` renormalizes the weights over the lists that actually
 * returned hits, which the native `weighted` reranker does not do; an empty
 * lexical list on a store without the second view degrades to the dense order
 * with its own scores; `searchDense` / `searchNames` / `searchLexical` are the
 * per-channel ablations the benchmark report is built from; and `searchWith`
 * has to run two fusion strategies over identical candidates.
 *
 * So this is no reimplementation of zvec's `weighted` reranker and does not
 * rank identically to one. zvec normalizes each list analytically (FTS →
 * `2·atan(s)/π`, COSINE → `1 − s/2`) and multiplies the weights as given;
 * `fuseLists` min-max normalizes over the candidate pool. Over identical pools
 * (`benchmarks/run_native_rerank.ts`, 200 BFCL queries, the shipped pool of
 * 64) the top hit agrees on 96% of queries and the whole top-8 order on 15%.
 *
 * An earlier note here claimed an exact match on 10 probe queries and blamed a
 * `mutex lock failed` abort at process.exit on multiQuerySync. Neither
 * survived measurement: 10 queries is what 96% top-1 agreement looks like, and
 * that abort belongs to `onnxruntime-node` 1.21.0 (see `src/index.ts`). That
 * benchmark ends in `process.exit(0)` with both handles open as the regression
 * probe, and exits 0 on macOS, Linux and Windows.
 */
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import {
  ZVecCollectionSchema,
  ZVecCreateAndOpen,
  ZVecDataType,
  ZVecIndexType,
  ZVecOpen,
} from "@zvec/zvec";
import { currentModelId, type EmbedFn } from "./model.ts";
import { bm25Rank, type RankMatch } from "./bm25.ts";
import { corpusSignature, type ToolDocument } from "./signature.ts";
import {
  fuseLists,
  rrfLists,
  RRF_K,
  HYBRID_WEIGHTS,
  SINGLE_VIEW_WEIGHTS,
  type FusionWeights,
  type SearchHit,
  type WeightedHits,
} from "./fusion.ts";

const DENSE_FIELD = "embedding";
/** The property-name dense view; only present on stores built with it. */
const NAME_FIELD = "names";
/** Scalar field holding the document text; zvec indexes it with BM25. */
const TEXT_FIELD = "text";
const COLLECTION_NAME = "tools";
/**
 * The tokenizer the index is built with. `standard` follows Unicode word
 * boundaries, so CJK stays searchable (as characters) without a dictionary.
 * `stemmer` is what the hand-rolled sparse channel lacks: plural and tense
 * fold together. `standard` also keeps `snake_case` names as one token — a
 * query for `alpha` does not reach `alpha_beta` — which is why `ngram` is
 * measured as an alternative (see `benchmarks/REPORT.md` §5).
 */
const DEFAULT_TOKENIZER = "standard";
const DEFAULT_FILTERS = ["lowercase", "stemmer"];

export interface FtsOptions {
  /** `standard` (default), `ngram`, `jieba` or `whitespace`. */
  tokenizer?: string;
  /** Token filters; default `["lowercase", "stemmer"]`. */
  filters?: readonly string[];
  /**
   * Tokenizer/filter parameters zvec takes as one JSON object: `max_token_length`
   * (standard), `ngram_min`/`ngram_max`/`token_chars` (ngram), `jieba_dict_dir`/
   * `user_dict_path`/`cut_mode` (jieba), `stemmer_lang` (stemmer).
   */
  extra?: Readonly<Record<string, unknown>>;
}

interface ResolvedFts {
  tokenizer: string;
  filters: string[];
  extra: Record<string, unknown>;
}

function resolveFts(options: FtsOptions = {}): ResolvedFts {
  return {
    tokenizer: options.tokenizer ?? DEFAULT_TOKENIZER,
    filters: [...(options.filters ?? DEFAULT_FILTERS)],
    extra: { ...(options.extra ?? {}) },
  };
}

/**
 * Stable one-line description of the tokenizer, mixed into the corpus
 * signature: the token stream is baked in at build time, so a store built with
 * one tokenizer must never be reopened as another.
 */
function ftsLayout(fts: ResolvedFts): string {
  const extra = Object.keys(fts.extra)
    .sort()
    .map((key) => `${key}=${JSON.stringify(fts.extra[key])}`)
    .join(",");
  return `fts:${fts.tokenizer}|${fts.filters.join("+")}|${extra}`;
}

/**
 * The tokenizer part of the store key, defaulted. Exported beside
 * `storeSignature` so both halves of that key can be read from one place.
 */
export function describeFts(options: FtsOptions = {}): string {
  return ftsLayout(resolveFts(options));
}

/**
 * The store key for a document set built with `options`.
 *
 * Exported because the extension has to name the store directory itself, and it
 * must compute the same string the index does: two implementations of this key
 * would drift the moment another option joined it, and the failure mode is a
 * store that is rebuilt on every turn. It is also where the doc prefix enters —
 * a prefix changes every vector exactly like a different model would, and the
 * corpus hash cannot see it, so it rides in the layout string beside the
 * tokenizer: same corpus, two prefixes, two stores.
 */
export function storeSignature(
  documents: readonly ToolDocument[],
  options: IndexBuildOptions = {},
): string {
  const docPrefix = options.docPrefix ?? "";
  const layout = describeFts(options.fts) + (docPrefix ? `|doc:${docPrefix}` : "");
  return corpusSignature(documents, options.modelId ?? currentModelId(), layout);
}

/** zvec's documented ceiling on documents per write call. */
const INSERT_BATCH = 512;

/**
 * The configured embedder is imported on first use. transformers.js costs about
 * a second to load and drags in onnxruntime; a caller that never needs dense
 * vectors — a store opened from cache, a session on the BM25 fallback — should
 * not pay for either.
 */
let sharedEmbedder: Promise<EmbedFn> | null = null;

function defaultEmbed(texts: readonly string[]): Promise<number[][]> {
  sharedEmbedder ??= import("./embedder.ts").then((module) => module.defaultEmbed());
  return sharedEmbedder.then((embed) => embed(texts));
}

/** How the two (or three) channels' rankings are combined. */
export type FusionMode = "weighted" | "rrf";

export interface SearchOptions {
  /** Channel weight for the weighted sum (and for RRF, as a channel weight). */
  denseWeight?: number;
  /** Second dense view; ignored when the store was built without it. */
  nameWeight?: number;
  lexicalWeight?: number;
  /** `weighted` (shipped) or `rrf`; see `src/fusion.ts`. */
  fusion?: FusionMode;
  /** RRF only: the rank damping constant, default 60. */
  rrfK?: number;
}

export interface IndexBuildOptions {
  /**
   * Dense embedding function. Defaults to the transformers.js model named by
   * `EMBED_MODEL`. A host that already holds vectors — an in-process model, a
   * proxy, a vector service — supplies its own here.
   */
  embedFn?: EmbedFn;
  /**
   * Identity of `embedFn`, mixed into the corpus signature. Required whenever
   * a custom `embedFn` is passed, or its vectors share a cache namespace with
   * the default model's.
   */
  modelId?: string;
  /**
   * FTS tokenizer. Defaults to `standard` + `["lowercase", "stemmer"]`, which
   * splits `snake_case` names into their parts. The choice is part of the store
   * key, so a different analyzer means a different store.
   */
  fts?: FtsOptions;
  /**
   * Instruction prepended to the query on the **dense side only**, never to the
   * documents and never to the lexical query: Qwen3-Embedding expects one, and
   * feeding "Instruct: retrieve the tool …" into BM25 would rank the words of
   * the instruction against every tool description.
   */
  queryPrefix?: string;
  /**
   * Prefix prepended to every document before it is embedded, on both dense
   * views and never on the lexical text. EmbeddingGemma is trained with
   * `title: none | text: ` on the document against a different prompt on the
   * query, so this is not decoration: one side without it loses more than
   * prefixing neither. Empty for every symmetric model.
   */
  docPrefix?: string;
  /**
   * Default fusion weights for this store, overriding the built-in table.
   * Recorded on the index, so `/pi-tools-status` prints the weights actually used
   * and a caller can still pass its own per-query.
   */
  weights?: FusionWeights;
}

type ZVecCollection = ReturnType<typeof ZVecCreateAndOpen>;

interface IndexMeta {
  signature: string;
  dim: number;
}

function makeSchema(dim: number, fts: ResolvedFts, nameView: boolean): ZVecCollectionSchema {
  return new ZVecCollectionSchema({
    name: COLLECTION_NAME,
    vectors: [
      { name: DENSE_FIELD, dataType: ZVecDataType.VECTOR_FP32, dimension: dim },
      ...(nameView
        ? [{ name: NAME_FIELD, dataType: ZVecDataType.VECTOR_FP32, dimension: dim }]
        : []),
    ],
    fields: [
      {
        name: TEXT_FIELD,
        dataType: ZVecDataType.STRING,
        indexParams: {
          indexType: ZVecIndexType.FTS,
          tokenizerName: fts.tokenizer,
          filters: fts.filters,
          ...(Object.keys(fts.extra).length > 0 ? { extraParams: JSON.stringify(fts.extra) } : {}),
        },
      },
    ],
  });
}

/**
 * Whether to build the second dense view: every document must carry `names`.
 * A corpus that omits it — a benchmark comparing document shapes, or a caller
 * that opts out — gets exactly the v2 store, schema and weights.
 */
function hasNameView(documents: readonly ToolDocument[]): boolean {
  return documents.length > 0 && documents.every((doc) => doc.names !== undefined);
}

export class ZvecToolIndex {
  private collection: ZVecCollection | null;
  private readonly denseCache = new Map<string, number[]>();
  private readonly embedFn: EmbedFn;
  /** How this index was produced: fresh build, disk cache hit, or BM25 fallback. */
  readonly origin: "built" | "cached" | "fallback";
  readonly buildMs: number;
  /** True when the store has a `names` vector field; drives the default weights. */
  readonly hasNameField: boolean;
  /** The embedder identity the store was keyed on. */
  readonly modelId: string;
  /** Dense-side query instruction; empty for the local model. */
  readonly queryPrefix: string;
  /** Channel weights used when the caller passes none. */
  readonly weights: FusionWeights;
  /** Why the store is BM25-only; `null` for a real store. */
  readonly fallbackReason: "embed" | "index" | null;

  readonly documents: readonly ToolDocument[];

  private constructor(
    collection: ZVecCollection | null,
    documents: readonly ToolDocument[],
    state: {
      origin: "built" | "cached" | "fallback";
      buildMs: number;
      embedFn: EmbedFn;
      hasNameField: boolean;
      modelId: string;
      queryPrefix: string;
      weights?: FusionWeights;
      fallbackReason: "embed" | "index" | null;
    },
  ) {
    this.collection = collection;
    this.documents = documents;
    this.origin = state.origin;
    this.buildMs = state.buildMs;
    this.embedFn = state.embedFn;
    this.hasNameField = state.hasNameField;
    this.modelId = state.modelId;
    this.queryPrefix = state.queryPrefix;
    this.weights = state.weights ?? (state.hasNameField ? HYBRID_WEIGHTS : SINGLE_VIEW_WEIGHTS);
    this.fallbackReason = state.fallbackReason;
  }

  /**
   * Open the persisted index when the corpus is unchanged, otherwise build it.
   * Any zvec/embedding failure degrades to a BM25-only index rather than
   * throwing, so tool_search keeps working. `fallbackReason` tells the caller
   * which half failed, so a remote embedder can be retried against the local
   * model instead of leaving a dense-less session behind.
   */
  static async openOrBuild(
    documents: readonly ToolDocument[],
    dbDir: string,
    metaPath: string,
    options: IndexBuildOptions = {},
  ): Promise<ZvecToolIndex> {
    const started = Date.now();
    const embedFn = options.embedFn ?? defaultEmbed;
    const fts = resolveFts(options.fts);
    const nameView = hasNameView(documents);
    const modelId = options.modelId ?? currentModelId();
    const queryPrefix = options.queryPrefix ?? "";
    const docPrefix = options.docPrefix ?? "";
    // The doc prefix changes the vectors exactly like a different model would,
    // and the hash cannot see it, so it rides in the layout string beside the
    // tokenizer: same corpus, two prefixes, two stores.
    const signature = storeSignature(documents, options);
    const base = {
      embedFn,
      hasNameField: nameView,
      modelId,
      queryPrefix,
      weights: options.weights,
    };
    const failed = (reason: "embed" | "index", error: unknown): ZvecToolIndex => {
      console.error(
        `[pi-tools-search] index build failed (${reason}), falling back to BM25: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
      return new ZvecToolIndex(null, documents, {
        ...base,
        origin: "fallback",
        buildMs: Date.now() - started,
        fallbackReason: reason,
      });
    };

    const cached = readMeta(metaPath);
    if (cached && cached.signature === signature && existsSync(dbDir)) {
      try {
        // ZVecCreateAndOpen refuses an existing path; ZVecOpen is the read path.
        const collection = ZVecOpen(dbDir);
        return new ZvecToolIndex(collection, documents, {
          ...base,
          origin: "cached",
          buildMs: Date.now() - started,
          fallbackReason: null,
        });
      } catch {
        // Corrupt or schema-mismatched store: fall through and rebuild.
      }
    }

    let embedded: number[][];
    try {
      const texts = documents.map((doc) => docPrefix + doc.text);
      // One batch for both views: the embedder already chunks at 32 (local) or
      // 20 (the service's limit), and the query path embeds each query once for
      // both fields, so a second call here would only buy a second model warm-up.
      embedded = await embedFn(
        nameView ? [...texts, ...documents.map((doc) => docPrefix + (doc.names ?? ""))] : texts,
      );
    } catch (error) {
      return failed("embed", error);
    }

    try {
      rmSync(dbDir, { recursive: true, force: true });
      mkdirSync(dirname(dbDir), { recursive: true });
      const denseVecs = embedded.slice(0, documents.length);
      const nameVecs = nameView ? embedded.slice(documents.length) : [];
      const dim = denseVecs[0]?.length ?? 384;

      const collection = ZVecCreateAndOpen(dbDir, makeSchema(dim, fts, nameView));
      // zvec caps one write at 1024 documents (`Too many docs: N exceeds max
      // write batch size`), and a 1000+ tool corpus (every BFCL function, a
      // few MCP servers) blows straight through it. Insert in chunks.
      for (let start = 0; start < documents.length; start += INSERT_BATCH) {
        const rows: Parameters<ZVecCollection["insertSync"]>[0] = [];
        const end = Math.min(start + INSERT_BATCH, documents.length);
        for (let i = start; i < end; i++) {
          rows.push({
            id: documents[i].id,
            vectors: {
              [DENSE_FIELD]: denseVecs[i],
              ...(nameView ? { [NAME_FIELD]: nameVecs[i] } : {}),
            },
            // The FTS index reads this field; the text is what Pi's own
            // document builder produced, so the lexical channel ranks exactly
            // the text the dense channel was given.
            fields: { [TEXT_FIELD]: documents[i].text },
          });
        }
        collection.insertSync(rows);
      }

      const meta: IndexMeta = { signature, dim };
      writeFileSync(metaPath, JSON.stringify(meta));

      return new ZvecToolIndex(collection, documents, {
        ...base,
        origin: "built",
        buildMs: Date.now() - started,
        fallbackReason: null,
      });
    } catch (error) {
      return failed("index", error);
    }
  }

  /** True when zvec is unavailable and queries go through BM25 instead. */
  get isFallback(): boolean {
    return this.collection === null;
  }

  private async queryDense(query: string): Promise<number[]> {
    // Cache on the prefixed text so both prefix styles can coexist in one
    // process without serving each other's vectors.
    const text = this.queryPrefix + query;
    const cached = this.denseCache.get(text);
    if (cached) return cached;
    const [vec] = await this.embedFn([text]);
    this.denseCache.set(text, vec);
    return vec;
  }

  async searchDense(query: string, k: number): Promise<SearchHit[]> {
    return this.searchField(DENSE_FIELD, query, k);
  }

  /**
   * The property-name view on its own, for the ablation in §5.2. Returns no
   * hits when the store was built without the field.
   */
  async searchNames(query: string, k: number): Promise<SearchHit[]> {
    if (!this.hasNameField) return [];
    return this.searchField(NAME_FIELD, query, k);
  }

  private async searchField(field: string, query: string, k: number): Promise<SearchHit[]> {
    if (!this.collection) return [];
    const qvec = await this.queryDense(query);
    const hits = this.collection.querySync({
      fieldName: field,
      vector: qvec,
      topk: k,
    }) as Array<{ id: string | number; score: number }>;
    return hits.map((h) => ({ id: String(h.id), score: h.score }));
  }

  /**
   * The lexical channel on its own: zvec's FTS index, ranked by its native
   * BM25. No dense query is issued and no fusion happens, so this is the
   * ablation that answers "what does the full-text half do by itself?".
   *
   * Unlike `search`, a query the tokenizer reduces to nothing returns no hits
   * rather than falling back to dense: the caller asked for this channel.
   */
  async searchLexical(query: string, k: number): Promise<SearchHit[]> {
    if (!this.collection) return [];
    const hits = this.collection.querySync({
      fieldName: TEXT_FIELD,
      fts: { matchString: query },
      topk: k,
    }) as Array<{ id: string | number; score: number }>;
    return hits.map((h) => ({ id: String(h.id), score: h.score }));
  }

  /**
   * Hybrid search over every channel with client-side weighted fusion.
   * Degrades to BM25 (index unavailable), dense-only (a query the FTS index
   * tokenizes to nothing), or BM25 (query-time failure) before it ever throws
   * at the caller.
   *
   * Weights default to what the store recorded: `0.20 / 0.40 / 0.40` for the
   * local model, `0.70 / 0.15 / 0.15` for the remote one, and the caller's own
   * table when a store carries one. `searchWith` is the same call with the
   * fusion spelled out, which is how a caller holds it fixed across variants.
   */
  async search(query: string, k: number): Promise<RankMatch[]> {
    return this.searchWith(query, k);
  }

  /**
   * Same as `search`, with the fusion strategy (and its parameters) made
   * explicit, so a host can compare two fusion strategies over the identical
   * candidate lists — the two must differ in the fusion and in nothing else.
   */
  async searchWith(query: string, k: number, options: SearchOptions = {}): Promise<RankMatch[]> {
    const defaults = this.weights;
    const {
      denseWeight = defaults.dense,
      nameWeight = defaults.name,
      lexicalWeight = defaults.lexical,
      fusion = "weighted",
      rrfK = RRF_K,
    } = options;
    if (!this.collection) {
      return bm25Rank(query, this.documents, k);
    }
    try {
      const qvec = await this.queryDense(query);
      // `k` here is the caller's candidate pool, not its result count: the
      // fusion below sees `k` hits per channel, and a wider pool only ever
      // widens what the weighted sum can promote (zvec's own default is
      // max(topk, 10) per sub-query, which is what `pool` falls back to).
      const pool = Math.max(k, 10);
      const queryField = (params: Parameters<ZVecCollection["querySync"]>[0]) =>
        this.collection!.querySync(params).map((h: { id: string | number; score: number }) => ({
          id: String(h.id),
          score: h.score,
        }));
      // One query vector for both dense fields: `queryDense` embeds once and
      // caches, so the second view costs an ANN lookup, not an embedding.
      const denseHits = queryField({ fieldName: DENSE_FIELD, vector: qvec, topk: pool });
      const nameHits = this.hasNameField
        ? queryField({ fieldName: NAME_FIELD, vector: qvec, topk: pool })
        : [];
      const lexicalHits = queryField({
        fieldName: TEXT_FIELD,
        fts: { matchString: query },
        topk: pool,
      });
      if (lexicalHits.length === 0 && !this.hasNameField) {
        // Unchanged single-view behavior: a query the tokenizer drops returns
        // the dense order with its own scores, no rescaling.
        return denseHits.slice(0, k).map((hit: SearchHit) => ({ name: hit.id, score: hit.score }));
      }
      const lists: WeightedHits[] = [
        { hits: denseHits, weight: denseWeight },
        ...(this.hasNameField ? [{ hits: nameHits, weight: nameWeight }] : []),
        { hits: lexicalHits, weight: lexicalWeight },
      ];
      const fused = fusion === "rrf" ? rrfLists(lists, rrfK) : fuseLists(lists);
      return fused.slice(0, k);
    } catch (error) {
      console.error(
        `[pi-tools-search] query failed, falling back to BM25: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
      return bm25Rank(query, this.documents, k);
    }
  }

  close(): void {
    try {
      this.collection?.closeSync();
    } catch {
      // Already closed.
    }
    this.collection = null;
  }
}

function readMeta(path: string): IndexMeta | null {
  try {
    if (!existsSync(path)) return null;
    const parsed = JSON.parse(readFileSync(path, "utf8")) as IndexMeta;
    // Older stores also carried the TF-IDF vocabulary and IDF table; their
    // signature no longer matches, so only the shape written here is checked.
    if (typeof parsed.signature !== "string") return null;
    return parsed;
  } catch {
    return null;
  }
}
