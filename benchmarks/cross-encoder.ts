/**
 * Cross-encoder reranker over an already-fused candidate pool.
 *
 * The fused ranker is a bi-encoder: query and document never see each other, so
 * "weather forecast" and `get_stock_price` can sit in the same neighbourhood as
 * long as both look weather-ish on their own. A cross-encoder reads the pair
 * together and is the standard second stage — it cannot retrieve (too slow over
 * 1k+ tools) but it can reorder a pool of 16-64 cheaply enough.
 *
 * Why this file exists rather than a flag in `src/index.ts`: R@1 is what the
 * e2e number is made of (gold at position 0 → 94.5% picked, position 1 → 61.8%),
 * and whether a reranker can move it is a measurement, not a guess. The
 * benchmark (`run_cross_encoder.ts`) answers that offline first; the extension
 * stays untouched until it does.
 *
 * Model choice is an env var, not a constant: `RERANK_MODEL`. The default is
 * the multilingual `bge-reranker-base` because this package has always refused
 * to ship an English-only model (see `embedder.ts`), and the query mix in the
 * BFCL set is English while a real install is not. `Xenova/ms-marco-MiniLM-L-6-v2`
 * (22M, English) is the speed reference point.
 */
import { homedir } from "node:os";
import { join } from "node:path";
import { AutoModelForSequenceClassification, AutoTokenizer, env } from "@huggingface/transformers";
import type { Tensor } from "@huggingface/transformers";

env.cacheDir =
  process.env.PI_TOOLS_SEARCH_MODEL_CACHE ?? join(homedir(), ".cache", "pi-tools-search");
if (process.env.HF_MIRROR === "1") {
  env.remoteHost = "https://hf-mirror.com";
}

/** Multilingual, 278M. The default; the point is quality, not speed. */
export const DEFAULT_RERANK_MODEL = "Xenova/bge-reranker-base";
/** English, 22.7M. The speed reference; wrong tool for a Chinese query. */
export const TINY_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2";

type Tokenizer = Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>;
type RerankModel = Awaited<ReturnType<typeof AutoModelForSequenceClassification.from_pretrained>>;

/** The subset of transformers.js dtypes this harness ever asks for. */
export type RerankDtype = "q8" | "fp16" | "fp32" | "auto";

export interface CrossEncoderOptions {
  id?: string;
  /** transformers.js dtype: "q8", "fp16", "fp32". q8 first, fp32 on failure. */
  dtype?: RerankDtype;
  /** Pairs per forward pass. Bigger is faster until memory says otherwise. */
  batch?: number;
  /** Token budget for query + document. bge-reranker is trained at 512. */
  maxLength?: number;
}

function sigmoid(value: number): number {
  return 1 / (1 + Math.exp(-value));
}

/**
 * One loaded cross-encoder. `score` is pairwise and batched; callers pass the
 * whole pool at once and sort by the returned scores.
 */
export class CrossEncoder {
  readonly id: string;
  readonly dtype: string;
  readonly batch: number;
  readonly maxLength: number;
  readonly loadMs: number;
  private readonly tokenizer: Tokenizer;
  private readonly model: RerankModel;

  private constructor(
    id: string,
    dtype: string,
    tokenizer: Tokenizer,
    model: RerankModel,
    options: Required<Pick<CrossEncoderOptions, "batch" | "maxLength">>,
    loadMs: number,
  ) {
    this.id = id;
    this.dtype = dtype;
    this.tokenizer = tokenizer;
    this.model = model;
    this.batch = options.batch;
    this.maxLength = options.maxLength;
    this.loadMs = loadMs;
  }

  static async load(options: CrossEncoderOptions = {}): Promise<CrossEncoder> {
    const id = options.id ?? process.env.RERANK_MODEL ?? DEFAULT_RERANK_MODEL;
    const batch = options.batch ?? Number(process.env.RERANK_BATCH ?? 8);
    const maxLength = options.maxLength ?? Number(process.env.RERANK_MAX_LEN ?? 512);
    const started = Date.now();
    const tokenizer = await AutoTokenizer.from_pretrained(id);
    // A repo without the requested quantization should not kill the run; q8 is
    // an optimisation, and the fallback doubles the download once at most.
    const preferred: RerankDtype =
      options.dtype ?? (process.env.RERANK_DTYPE as RerankDtype | undefined) ?? "q8";
    let dtype = preferred;
    let model: RerankModel;
    try {
      model = await AutoModelForSequenceClassification.from_pretrained(id, { dtype: preferred });
    } catch (error) {
      if (preferred === "fp32") throw error;
      console.warn(
        `[rerank] ${id} has no ${preferred} weights (${error instanceof Error ? error.message : String(error)}); retrying fp32`,
      );
      dtype = "fp32";
      model = await AutoModelForSequenceClassification.from_pretrained(id, { dtype: "fp32" });
    }
    return new CrossEncoder(
      id,
      dtype,
      tokenizer,
      model,
      { batch, maxLength },
      Date.now() - started,
    );
  }

  /**
   * Relevance of every document to one query, in input order.
   *
   * Single-label rerankers (bge, ms-marco) emit one logit per pair and are read
   * through a sigmoid, which is monotone and therefore only there for legible
   * output. A two-label checkpoint is read as P(relevant), so the same caller
   * works with either.
   */
  async score(query: string, documents: readonly string[]): Promise<number[]> {
    const scores: number[] = [];
    for (let start = 0; start < documents.length; start += this.batch) {
      const pairs = documents.slice(start, start + this.batch);
      const inputs = this.tokenizer(
        pairs.map(() => query),
        {
          text_pair: pairs,
          padding: true,
          truncation: true,
          max_length: this.maxLength,
        },
      );
      const output = (await this.model(inputs)) as { logits: Tensor };
      const [rows, columns] = output.logits.dims as [number, number];
      const data = output.logits.data as Float32Array;
      for (let row = 0; row < rows; row++) {
        if (columns === 1) {
          scores.push(sigmoid(data[row]));
          continue;
        }
        // Two labels: softmax over the row, keep the last ("relevant").
        let max = Number.NEGATIVE_INFINITY;
        for (let column = 0; column < columns; column++) {
          const value = data[row * columns + column];
          if (value > max) max = value;
        }
        let sum = 0;
        const exps: number[] = [];
        for (let column = 0; column < columns; column++) {
          const value = Math.exp(data[row * columns + column] - max);
          exps.push(value);
          sum += value;
        }
        scores.push(exps[columns - 1] / sum);
      }
    }
    return scores;
  }
}
