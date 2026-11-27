/**
 * The local embedding models this extension knows how to load.
 *
 * Kept apart from the transformers.js loader (`embedder.ts`) for two reasons:
 * the index key needs a model id without paying for the transformer import, and
 * `EmbedFn` is the seam a host uses to supply its own vectors — an in-process
 * model, a proxy, a vector service — without touching the ranker.
 *
 * A model is more than an id. Four things travel with it, and getting any of
 * them wrong degrades silently rather than loudly:
 *
 *   dim      the store schema is built from it, so a mismatch is a rebuild;
 *   pooling  mean for most, last-token for decoders such as Qwen3 — mean-pooling
 *            a decoder's last hidden states averages padding-adjacent positions
 *            and loses most of the signal;
 *   prefixes an instruction-aware model wants a task sentence on the query, and
 *            EmbeddingGemma wants a different one on the document. Applied to
 *            the dense side only, never to the lexical text;
 *   dtype    `q8` is what makes a 0.6B model usable on a laptop CPU at all.
 *
 * None of this is free to change after the fact: the vectors are baked into the
 * store, so the signature mixes in `id` (and the doc prefix, in `zvec-index.ts`).
 */

/** How the token-level hidden states collapse into one vector. */
export type Pooling = "mean" | "last_token" | "cls" | "eos";

/** `static` is a token-embedding lookup table with no transformer behind it. */
export type ModelFamily = "transformer" | "static";

export interface LocalModelSpec {
  /** transformers.js repo id, also the store's identity. */
  id: string;
  /** Extra names accepted by `EMBED_MODEL`, all lowercase. */
  aliases: readonly string[];
  family: ModelFamily;
  dim: number;
  pooling: Pooling;
  dtype: "fp32" | "fp16" | "q8" | "int8";
  /** Texts per forward pass. Bigger is faster until the padding outweighs it. */
  batch: number;
  /** Prepended to the query on the dense side only. */
  queryPrefix: string;
  /** Prepended to every document before it is embedded. Never to the FTS text. */
  docPrefix: string;
  /**
   * For `family: "static"`, the ONNX graph to run instead of a safetensors
   * table. Set this and the model is a graph whose output is already pooled;
   * leave it off and `model2vec.ts` averages the table itself.
   */
  onnxFile?: string;
  /**
   * The commit zvec-grep ships for this repo, when it ships one. Only used to
   * reuse its model cache exactly; our own download still follows `main`.
   */
  revision?: string;
  /** One line for the docs: what this model is, and why you would pick it. */
  note: string;
}

/**
 * Qwen3-Embedding's instruction. The family is trained with a task sentence on
 * the query and plain documents, and the trailing `Query: ` is part of the
 * template, not decoration.
 */
export const QWEN_INSTRUCT =
  "Instruct: Given a user request, retrieve the tool whose description performs it\nQuery: ";

/**
 * EmbeddingGemma's asymmetric prompts. Documented on the model card as
 * `task: search result | query: {q}` against `title: {t} | text: {d}`, and the
 * two are not interchangeable: prefixing only the query scores worse than
 * prefixing neither.
 */
export const GEMMA_QUERY_PREFIX = "task: search result | query: ";
export const GEMMA_DOC_PREFIX = "title: none | text: ";

export const LOCAL_MODELS: readonly LocalModelSpec[] = [
  {
    id: "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
    aliases: ["minilm", "multilingual"],
    family: "transformer",
    dim: 384,
    pooling: "mean",
    dtype: "fp32",
    batch: 32,
    queryPrefix: "",
    docPrefix: "",
    note: "384-d transformer, 487 MB: the strongest Chinese recall here, at 11 ms per query",
  },
  {
    id: "minishlab/potion-code-16M-v2",
    aliases: ["potion", "potion-code", "potion-code-16m", "potion-code-16m-v2"],
    family: "static",
    dim: 256,
    pooling: "mean",
    dtype: "fp32",
    batch: 128,
    queryPrefix: "",
    docPrefix: "",
    revision: "e9d2a44ca6a05ac6685f3b23709ea57eb7352d5b",
    note: "the dependency-free option: 16M static table, 34 MB, no onnxruntime, 2.6 ms per query, English-only vocabulary",
  },
  {
    id: "onnx-community/Qwen3-Embedding-0.6B-ONNX",
    aliases: [
      "qwen3",
      "qwen3-embedding",
      "qwen3-embedding-0.6b",
      "local/qwen3-embedding-0.6b",
      "qwen/qwen3-embedding-0.6b",
    ],
    family: "transformer",
    dim: 1024,
    pooling: "last_token",
    dtype: "q8",
    batch: 8,
    queryPrefix: QWEN_INSTRUCT,
    docPrefix: "",
    note: "0.6B instruction-aware decoder, 1024-d: the same family as the remote backend",
  },
  {
    id: "onnx-community/embeddinggemma-300m-ONNX",
    aliases: [
      "gemma",
      "gemma3",
      "embeddinggemma",
      "embeddinggemma-300m",
      "local/embeddinggemma-300m",
      "google/embeddinggemma-300m",
    ],
    family: "transformer",
    dim: 768,
    pooling: "mean",
    dtype: "q8",
    batch: 8,
    queryPrefix: GEMMA_QUERY_PREFIX,
    docPrefix: GEMMA_DOC_PREFIX,
    note: "300M Gemini-lineage embedder, 768-d, 2048-token window, asymmetric prompts",
  },
  {
    id: "hotchpotch/bekko-static-embedding-v1",
    aliases: ["bekko", "bekko-static", "bekko-256", "bekko-static-embedding-v1", "default"],
    family: "static",
    dim: 256,
    pooling: "mean",
    dtype: "int8",
    batch: 32,
    queryPrefix: "",
    docPrefix: "",
    onnxFile: "onnx/model_int8_dim256.onnx",
    note: "the shipped default: 200k-vocabulary static table cut to 256 of its 1024 dims, INT8, 52 MB, 40 languages including Chinese",
  },
];

/**
 * `hotchpotch/bekko-static-embedding-v1`, 256 dimensions.
 *
 * The default is a static table that keeps a real vocabulary: 200k WordPiece
 * tokens over 40 languages, so a Chinese or mixed query still has something to
 * look up, and the whole dense side is still a table lookup rather than an
 * attention pass — 52 MB of weights, ~1 s to build 1,094 tools, 3.7 ms per
 * query. It needs `onnxruntime-node` (the graph is INT8 ONNX), which ships as
 * an optional dependency: npm installs it by default, and a platform with no
 * prebuilt binary still installs the package. There the default falls back to
 * `potion` with one warning (`chooseModel` in `backend.ts`) — a table that
 * cannot run is worse than a smaller one that can.
 *
 * `EMBED_MODEL=potion` is the dependency-free fallback — 34 MB, no onnxruntime —
 * at the price of an English-only vocabulary. The heavier transformers (minilm,
 * gemma, qwen3) buy another 2–3pp of R@8 for 300–600 MB and ~5× the latency.
 */
export const DEFAULT_MODEL_ID = "hotchpotch/bekko-static-embedding-v1";

/**
 * The model `EMBED_MODEL` names, read when asked rather than at import.
 *
 * A module-level snapshot would make the answer depend on which file happened
 * to be imported first, so a variable set later in the process — by a host that
 * loads this package per session — would keep getting the stale one. Changing it
 * invalidates every cached index, which is why it belongs to the session rather
 * than to the import.
 */
export function currentModelId(env: NodeJS.ProcessEnv = process.env): string {
  return env.EMBED_MODEL?.trim() || DEFAULT_MODEL_ID;
}

/** Maps each text to one fixed-length vector; implementations normalize to unit length. */
export type EmbedFn = (texts: readonly string[]) => Promise<number[][]>;

/** The registered model for an id or alias, or `undefined` for an unknown name. */
export function findModel(name: string | undefined): LocalModelSpec | undefined {
  const wanted = (name ?? "").trim().toLowerCase().replace(/\/+$/, "");
  if (!wanted) return undefined;
  return LOCAL_MODELS.find(
    (model) =>
      model.id.toLowerCase() === wanted ||
      model.aliases.includes(wanted) ||
      model.id.toLowerCase().endsWith(`/${wanted}`),
  );
}

/**
 * A registered model for `name`, or a made-up spec for an unregistered HF repo.
 *
 * The fallback exists because `EMBED_MODEL` has always accepted any
 * transformers.js repo id, and that escape hatch predates this table. It assumes
 * what the old code hard-coded — mean pooling, fp32 — which is right for the
 * BERT-family embedders people reach for and wrong for a decoder, so the
 * registry is where a model belongs and this is only a safety net.
 */
export function resolveModel(name?: string): LocalModelSpec {
  const wanted = name ?? currentModelId();
  const known = findModel(wanted);
  if (known) return known;
  const id = wanted.trim() || DEFAULT_MODEL_ID;
  return {
    ...LOCAL_MODELS[0],
    id,
    aliases: [],
    dim: 0,
    note: "unregistered model id; assuming mean pooling, fp32 and no prefix",
  };
}
