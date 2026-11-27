/**
 * model2vec static embeddings, for `minishlab/potion-code-*`.
 *
 * model2vec has no transformer. A text is tokenized, each token id indexes one
 * row of a `[vocab, dim]` table, the rows are averaged and the mean is
 * L2-normalized. That is the whole forward pass — 63457 x 256 float16, 32 MB on
 * disk, and no onnxruntime involved.
 *
 * transformers.js cannot load it: there is no ONNX graph and `model2vec` is not
 * one of its architectures. So this module does the two things transformers.js
 * would have done — parse the weights and run the tokenizer — and nothing else:
 *
 *   - `model.safetensors` is read directly (the format is an 8-byte little
 *     endian header length, a JSON header, then the raw tensor bytes);
 *   - tokenization goes through `@huggingface/tokenizers`, the same pure-JS
 *     implementation transformers.js uses internally, so a WordPiece token
 *     boundary cannot drift from what the pipeline would produce.
 *
 * Both are read from the same cache directory transformers.js writes to, and
 * downloaded into it when missing, because a model that only works after a
 * manual `huggingface-cli` run is not a model the extension can offer.
 *
 * Before downloading, one read-only probe looks for the same table in
 * zvec-grep's cache: a Pi user who already installed zg has the 32 MB file on
 * disk, in a different layout but byte-for-byte the same weights.
 */
import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  renameSync,
  writeFileSync,
} from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import type { EmbedFn, LocalModelSpec } from "./model.ts";

/**
 * The two methods of `@huggingface/tokenizers` this file calls.
 *
 * Declared structurally rather than imported: the package's own declaration file
 * re-exports its internals without file extensions, which `NodeNext` cannot
 * resolve, so a direct import types as `any` and every call through it becomes
 * an unsafe-call lint error. Loading it lazily also keeps the 600 KB tokenizer
 * out of the way until a static model is actually used.
 */
export interface TokenizerLike {
  encode(text: string, options?: Record<string, unknown>): { ids: number[] };
}

interface TokenizerModule {
  Tokenizer: new (json: unknown, config?: Record<string, unknown>) => TokenizerLike;
}

export async function loadTokenizer(json: unknown): Promise<TokenizerLike> {
  const module = (await import("@huggingface/tokenizers")) as unknown as TokenizerModule;
  // `tokenizer_config` is optional for this format: potion ships none, and the
  // defaults the constructor fills in (right padding, no special tokens) are
  // exactly what a token-lookup model wants.
  return new module.Tokenizer(json, {});
}

/** Where transformers.js keeps weights, unless the caller moved it. */
export function cacheDir(): string {
  return process.env.PI_TOOLS_SEARCH_MODEL_CACHE ?? join(homedir(), ".cache", "pi-tools-search");
}

/** Files a model2vec store needs; anything else in the repo is documentation. */
const WEIGHT_FILES = ["config.json", "tokenizer.json", "model.safetensors"] as const;

/**
 * Where zvec-grep keeps its model caches: `$ZVEC_GREP_HOME/models`, which is
 * `~/.zvec-grep/models` unless the user moved its home. zg has no separate
 * model-cache variable — `ZVEC_GREP_HOME` is the only knob it reads.
 */
export function zvecGrepModelRoot(env: NodeJS.ProcessEnv = process.env, home = homedir()): string {
  const base = env.ZVEC_GREP_HOME?.trim() || join(home, ".zvec-grep");
  return join(base, "models");
}

/** `PI_TOOLS_SEARCH_REUSE_ZVEC_GREP=0` opts out of reading zvec-grep's model cache. */
export function reuseZvecGrep(env: NodeJS.ProcessEnv = process.env): boolean {
  const value = (env.PI_TOOLS_SEARCH_REUSE_ZVEC_GREP ?? "").trim().toLowerCase();
  return value !== "0" && value !== "false" && value !== "off";
}

/** The two files a model2vec table needs, as zvec-grep lays them out. */
export interface SharedWeights {
  weights: string;
  tokenizer: string;
}

/**
 * Finds `spec`'s table in zvec-grep's cache, or `null`.
 *
 * zg stores `model2vec/<repo with "/" → "--">/<revision>/model.safetensors`
 * plus `tokenizer/tokenizer.json`. Only the layout differs from ours: the probe
 * that compared the two caches found 63,457 x 256 identical rows and cosine
 * 1.0 on English and Chinese probes, so reuse is a path lookup, not a
 * conversion.
 *
 * The revision is matched exactly when the spec pins one: two revisions of the
 * same repo are different models, and indexing with someone else's weights
 * would change scores without changing the store signature. A table whose
 * `embeddings` shape disagrees with `spec.dim` is rejected for the same reason —
 * the store schema is already built from `dim`.
 */
export function findSharedWeights(
  spec: LocalModelSpec,
  root: string = zvecGrepModelRoot(),
): SharedWeights | null {
  if (spec.family !== "static" || spec.onnxFile) return null;
  const repoDir = join(root, "model2vec", spec.id.replaceAll("/", "--"));
  let revisions: string[];
  try {
    revisions = readdirSync(repoDir).sort();
  } catch {
    return null;
  }
  if (spec.revision) revisions = revisions.filter((name) => name === spec.revision);
  for (const revision of revisions) {
    const weights = join(repoDir, revision, "model.safetensors");
    const tokenizer = join(repoDir, revision, "tokenizer", "tokenizer.json");
    if (!existsSync(weights) || !existsSync(tokenizer)) continue;
    if (embeddingDim(weights) !== spec.dim) continue;
    return { weights, tokenizer };
  }
  return null;
}

/**
 * The `dim` of the `embeddings` tensor, read from the safetensors header only.
 *
 * A full `readStaticTable` would pull 32 MB off disk just to decide whether the
 * file is usable; the header is a few hundred bytes and all the probe needs.
 */
function embeddingDim(file: string): number | null {
  let fd: number | undefined;
  try {
    fd = openSync(file, "r");
    const head = Buffer.alloc(8);
    if (readSync(fd, head, 0, 8, 0) !== 8) return null;
    const length = Number(head.readBigUInt64LE(0));
    // One entry per tensor: 16 MB is far past any real header and short of a
    // corrupt length that would make us allocate an arbitrary buffer.
    if (!Number.isFinite(length) || length <= 0 || length > 16 * 1024 * 1024) return null;
    const header = Buffer.alloc(length);
    if (readSync(fd, header, 0, length, 8) !== length) return null;
    const tensor = (JSON.parse(header.toString("utf8")) as Record<string, { shape?: unknown }>)[
      "embeddings"
    ];
    const shape = tensor?.shape;
    if (!Array.isArray(shape) || shape.length !== 2) return null;
    return typeof shape[1] === "number" ? shape[1] : null;
  } catch {
    return null;
  } finally {
    if (fd !== undefined) closeSync(fd);
  }
}

export function repoHost(): string {
  return process.env.HF_MIRROR === "1" ? "https://hf-mirror.com" : "https://huggingface.co";
}

/**
 * Fetches one repo file into `into`, preserving any subdirectory in `file`.
 *
 * Bekko keeps its graphs under `onnx/`, so a flat `join(into, file)` would try
 * to write `…/onnx/model_int8_dim256.onnx` before `…/onnx` exists and throw
 * ENOENT on the very first download.
 */
export async function download(id: string, file: string, into: string): Promise<void> {
  const url = `${repoHost()}/${id}/resolve/main/${file}`;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} → HTTP ${response.status}`);
  const body = Buffer.from(await response.arrayBuffer());
  // The table is 32 MB and a truncated one parses as garbage rather than
  // throwing, so write beside the target and rename into place.
  const target = join(into, file);
  mkdirSync(dirname(target), { recursive: true });
  const temporary = `${target}.part`;
  writeFileSync(temporary, body);
  renameSync(temporary, target);
}

/** Half-precision → single, the standard bit-twiddling decode. */
export function halfToFloat(half: number): number {
  const sign = (half & 0x8000) >> 15;
  const exponent = (half & 0x7c00) >> 10;
  const fraction = half & 0x03ff;
  if (exponent === 0) return (sign ? -1 : 1) * 2 ** -24 * (fraction / 1024);
  if (exponent === 0x1f) return fraction ? NaN : (sign ? -1 : 1) * Number.POSITIVE_INFINITY;
  return (sign ? -1 : 1) * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

/** One `[vocab, dim]` token-embedding matrix, row-major, already float32. */
export interface StaticTable {
  vocab: number;
  dim: number;
  values: Float32Array;
}

interface SafetensorsHeader {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

/**
 * Reads `model.safetensors` into a flat float32 matrix.
 *
 * Only the shape this format actually uses is supported: one 2-D tensor named
 * `embeddings`. A different name or rank means the file is not the model we
 * think it is, and silently averaging the wrong axis would be worse than an
 * error at build time.
 */
export function readStaticTable(file: string): StaticTable {
  const buffer = readFileSync(file);
  if (buffer.length < 9) throw new Error(`${file}: not a safetensors file`);
  const headerLength = Number(buffer.readBigUInt64LE(0));
  const header = JSON.parse(buffer.subarray(8, 8 + headerLength).toString("utf8")) as Record<
    string,
    SafetensorsHeader
  >;
  const tensor = header["embeddings"];
  if (!tensor || !Array.isArray(tensor.shape) || tensor.shape.length !== 2) {
    throw new Error(`${file}: expected a 2-D "embeddings" tensor`);
  }
  const [vocab, dim] = tensor.shape;
  const dataStart = 8 + headerLength + tensor.data_offsets[0];
  const values = new Float32Array(vocab * dim);
  if (tensor.dtype === "F32") {
    const view = new DataView(buffer.buffer, buffer.byteOffset + dataStart, values.byteLength);
    for (let i = 0; i < values.length; i++) values[i] = view.getFloat32(i * 4, true);
  } else if (tensor.dtype === "F16") {
    const view = new DataView(buffer.buffer, buffer.byteOffset + dataStart, vocab * dim * 2);
    for (let i = 0; i < values.length; i++) values[i] = halfToFloat(view.getUint16(i * 2, true));
  } else {
    throw new Error(`${file}: unsupported embedding dtype ${tensor.dtype}`);
  }
  return { vocab, dim, values };
}

/**
 * Mean of the token rows, L2-normalized; the model2vec forward pass.
 *
 * An out-of-range id contributes nothing, and a text with no known tokens gets
 * the zero vector rather than NaN — `zvec` scores it last, which is the right
 * answer for "this text has nothing the model can read".
 */
export function embedWithTable(table: StaticTable, tokenIds: readonly number[]): number[] {
  const out = new Array<number>(table.dim).fill(0);
  let used = 0;
  for (const id of tokenIds) {
    if (!Number.isInteger(id) || id < 0 || id >= table.vocab) continue;
    const base = id * table.dim;
    for (let c = 0; c < table.dim; c++) out[c] += table.values[base + c];
    used++;
  }
  if (used === 0) return out;
  let norm = 0;
  for (let c = 0; c < table.dim; c++) {
    out[c] /= used;
    norm += out[c] * out[c];
  }
  norm = Math.sqrt(norm);
  if (norm > 0) for (let c = 0; c < table.dim; c++) out[c] /= norm;
  return out;
}

/** A loaded model2vec store: the tokenizer and the lookup table. */
export interface StaticModel {
  tokenizer: TokenizerLike;
  table: StaticTable;
}

/** Fetches any missing weight file into the cache, then loads them. */
export async function loadStaticModel(spec: LocalModelSpec): Promise<StaticModel> {
  if (reuseZvecGrep()) {
    const shared = findSharedWeights(spec);
    if (shared) {
      try {
        return {
          tokenizer: await loadTokenizer(JSON.parse(readFileSync(shared.tokenizer, "utf8"))),
          table: readStaticTable(shared.weights),
        };
      } catch {
        // zg's cache is not ours to trust: a half-written table or a tokenizer
        // its version cannot parse must not stop the extension from loading.
        // Fall through to our own cache, which validates as it goes.
      }
    }
  }
  const dir = join(cacheDir(), ...spec.id.split("/"));
  mkdirSync(dir, { recursive: true });
  for (const file of WEIGHT_FILES) {
    if (!existsSync(join(dir, file))) await download(spec.id, file, dir);
  }
  const tokenizer = await loadTokenizer(
    JSON.parse(readFileSync(join(dir, "tokenizer.json"), "utf8")),
  );
  return { tokenizer, table: readStaticTable(join(dir, "model.safetensors")) };
}

/** A token-lookup embedder for `spec`, loaded on first use. */
export function createStaticEmbed(spec: LocalModelSpec): EmbedFn {
  let ready: Promise<StaticModel> | null = null;
  return async (texts) => {
    ready ??= loadStaticModel(spec);
    const { tokenizer, table } = await ready;
    return texts.map((text) => embedWithTable(table, tokenizer.encode(text).ids));
  };
}
