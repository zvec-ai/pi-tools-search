/**
 * Static embeddings from a self-contained ONNX graph.
 *
 * `hotchpotch/bekko-static-embedding-v1` is the same kind of model as model2vec
 * — token id indexes a row of a `[vocab, dim]` table, the rows are averaged —
 * but it ships the forward pass as a graph instead of a safetensors table: one
 * `.onnx` per (dimension, precision), `input_ids` and `attention_mask` in,
 * `sentence_embedding` out. The graph does the averaging itself, so nothing
 * here pools; only the L2 pass is ours, because the export deliberately leaves
 * that to the caller.
 *
 * transformers.js cannot load this repo at all. There is no `config.json` to map
 * an architecture from, and the files are named per dimension
 * (`onnx/model_int8_dim256.onnx`) rather than the `onnx/model_{dtype}.onnx` it
 * looks for. So the session is built here and fed by hand, and the tokenizer is
 * the same `@huggingface/tokenizers` one model2vec uses.
 *
 * INT8 quantizes the stored table only: pooling and the output stay fp32, and
 * the model card puts the score loss against fp16 below 0.15 points.
 */
import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, join, sep } from "node:path";
import { fileURLToPath } from "node:url";
import type * as Onnx from "onnxruntime-node";
import type { EmbedFn, LocalModelSpec } from "./model.ts";
import { cacheDir, download, loadTokenizer, type TokenizerLike } from "./model2vec.ts";

type OnnxRuntime = typeof Onnx;

/**
 * The install command that actually reaches this module.
 *
 * `npm i onnxruntime-node` run in the user's project does nothing for an
 * extension that resolves the peer from Pi's package root, so the message names
 * that root instead — `…/node_modules/@zvec/pi-tools-search/src/static-onnx.ts`
 * resolves to the owner of `node_modules`. A checkout, whose path has no
 * `node_modules`, gets the bare command rather than a nonsense path.
 *
 * Exported for `backend.ts`: its fallback warning has to name the same command,
 * and deriving it anywhere else would guess a different root.
 */
export function installHint(): string {
  const parts = dirname(fileURLToPath(import.meta.url)).split(sep);
  const at = parts.lastIndexOf("node_modules");
  const root = at > 0 ? parts.slice(0, at).join(sep) : "";
  return root ? `npm i onnxruntime-node --prefix ${root}` : "npm i onnxruntime-node";
}

/**
 * onnxruntime-node is a native module and this is an extension that loads on
 * every Pi session, so it stays unimported until a graph is actually used — the
 * same reason `model2vec.ts` defers its tokenizer. It is declared as an optional
 * dependency, because a platform with no prebuilt binary must still be able to
 * install the package; the default model is a graph, so in practice it is
 * always there. The import stays lazy so a session that names
 * `EMBED_MODEL=potion` never pays for it.
 */
let onnx: Promise<OnnxRuntime> | null = null;
function runtime(): Promise<OnnxRuntime> {
  return (onnx ??= import("onnxruntime-node").catch((cause: unknown) => {
    throw new Error(
      "this static model ships an ONNX graph and onnxruntime-node is not " +
        `installed (\`${installHint()}\`); EMBED_MODEL=potion runs without it`,
      { cause },
    );
  }));
}

/** Resolves the runtime; a host can pass its own build of `onnxruntime-node`. */
export type OnnxLoader = () => Promise<OnnxRuntime>;

/** A loaded graph plus the tokenizer its vocabulary was trained for. */
interface StaticGraph {
  session: Onnx.InferenceSession;
  tokenizer: TokenizerLike;
  dim: number;
}

/**
 * Opens the graph, fetching whatever is missing into the cache first.
 *
 * The runtime is resolved before the first byte is fetched: bekko's weights and
 * tokenizer are 57 MB, and a machine without onnxruntime-node cannot run them,
 * so learning that afterwards means a download that bought nothing. This is the order that
 * makes a missing peer cost one failing `import`, not a wasted download.
 */
export async function loadGraph(
  spec: LocalModelSpec,
  loader: OnnxLoader = runtime,
): Promise<StaticGraph> {
  const onnxFile = spec.onnxFile;
  if (!onnxFile) throw new Error(`${spec.id}: static model without an onnxFile`);
  const { InferenceSession } = await loader();
  const dir = join(cacheDir(), ...spec.id.split("/"));
  mkdirSync(dir, { recursive: true });
  for (const file of ["tokenizer.json", onnxFile]) {
    if (!existsSync(join(dir, file))) await download(spec.id, file, dir);
  }
  const tokenizer = await loadTokenizer(
    JSON.parse(readFileSync(join(dir, "tokenizer.json"), "utf8")),
  );
  const session = await InferenceSession.create(join(dir, onnxFile));
  return { session, tokenizer, dim: spec.dim };
}

/** L2-normalize `dim` floats starting at `offset`; an all-zero row stays zero. */
function normalize(data: Float32Array, offset: number, dim: number): number[] {
  const out = new Array<number>(dim);
  let norm = 0;
  for (let c = 0; c < dim; c++) {
    out[c] = data[offset + c];
    norm += out[c] * out[c];
  }
  norm = Math.sqrt(norm);
  if (norm > 0) for (let c = 0; c < dim; c++) out[c] /= norm;
  return out;
}

/**
 * `input_ids` and `attention_mask` as int64, right-padded to the longest row.
 *
 * Padding is zero on both, which is what the reference backend feeds: id 0 is
 * `[PAD]`, and attention_mask 0 tells the graph's masked mean to skip the cell.
 */
function feed(ort: OnnxRuntime, rows: readonly number[][], width: number) {
  const cells = rows.length * width;
  const ids = new BigInt64Array(cells);
  const mask = new BigInt64Array(cells);
  rows.forEach((row, r) => {
    for (let c = 0; c < row.length; c++) {
      ids[r * width + c] = BigInt(row[c]);
      mask[r * width + c] = 1n;
    }
  });
  return {
    input_ids: new ort.Tensor("int64", ids, [rows.length, width]),
    attention_mask: new ort.Tensor("int64", mask, [rows.length, width]),
  };
}

/**
 * A static embedder that runs `spec.onnxFile`, loaded on first use.
 *
 * A text with no known tokens is answered without touching the graph: an
 * all-zero mask makes the masked mean 0/0, so the empty rows are filtered out
 * and given the zero vector, the same answer `embedWithTable` gives.
 */
export function createOnnxStaticEmbed(spec: LocalModelSpec, loader: OnnxLoader = runtime): EmbedFn {
  let ready: Promise<StaticGraph> | null = null;
  return async (texts) => {
    ready ??= loadGraph(spec, loader);
    const { session, tokenizer, dim } = await ready;
    const ort = await loader();
    const out: number[][] = [];
    for (let start = 0; start < texts.length; start += spec.batch) {
      const batch = texts.slice(start, start + spec.batch);
      const vectors = batch.map(() => new Array<number>(dim).fill(0));
      const filled: number[][] = [];
      const slots: number[] = [];
      batch.forEach((text, index) => {
        // No special tokens: the table was built without them, and a `[CLS]`
        // row would average in a vector the model never meant to include.
        const ids = tokenizer.encode(text, { add_special_tokens: false }).ids;
        if (ids.length === 0) return;
        filled.push(ids);
        slots.push(index);
      });
      if (filled.length > 0) {
        const width = filled.reduce((max, row) => Math.max(max, row.length), 1);
        const output = await session.run(feed(ort, filled, width));
        const value = output["sentence_embedding"];
        if (!(value instanceof ort.Tensor)) {
          throw new Error(`${spec.id}: sentence_embedding is not a tensor`);
        }
        // `spec.dim` is what the store schema was built from, so a graph whose
        // last axis disagrees is the wrong file, not a rounding difference.
        const [, columns] = value.dims;
        if (value.dims.length !== 2 || columns !== dim) {
          throw new Error(
            `${spec.id}: graph returns [${value.dims.join(", ")}], expected [${filled.length}, ${dim}]`,
          );
        }
        const data = value.data as Float32Array;
        slots.forEach((slot, row) => {
          vectors[slot] = normalize(data, row * dim, dim);
        });
      }
      out.push(...vectors);
    }
    return out;
  };
}
