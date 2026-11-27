/**
 * Optional remote embedder: Alibaba Cloud Model Studio (Bailian), OpenAI-compatible.
 *
 * The shipped default is local — `embedder.ts` runs the configured model on the
 * CPU so a `tool_search` call never waits on the network. This module exists
 * because the same ranker with `qwen3.7-text-embedding` scores 74.8 R@1 instead
 * of 62.8 (see `benchmarks/REPORT.md` §5.3–§5.4), and that is worth having
 * behind a switch. The price is one round trip per query (~120 ms p50 here), an
 * API key, and the tool corpus leaving the machine, so it is opt-in only:
 * `PI_TOOLS_SEARCH_EMBEDDER=bailian`.
 *
 * Contract notes that the index depends on:
 *
 *   - one unit-length vector per text, in input order (the API returns rows with
 *     an `index`, not necessarily sorted);
 *   - the service rejects batches larger than 20, so this chunks;
 *   - `dimensions` is fixed per process, because the dimension is baked into the
 *     collection schema at build time.
 *
 * Failures are the caller's problem, not silently swallowed: the index catches
 * them and rebuilds locally (build time) or answers from BM25 (query time).
 */
import type { EmbedFn } from "./model.ts";

export const BAILIAN_ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings";

/** The model the benchmark in §5.3 was measured with. */
export const DEFAULT_REMOTE_MODEL = "qwen3.7-text-embedding";
export const DEFAULT_REMOTE_DIM = 1024;

/**
 * Qwen3-Embedding expects the task instruction on the query side only; the
 * documents stay as they are. Prepended to every search query, never to the
 * corpus — the index applies it on the dense side alone.
 */
export const REMOTE_QUERY_PREFIX =
  "Instruct: Given a user request, retrieve the tool whose description performs it\nQuery: ";

/** Documented ceiling: "batch size is invalid, it should not be larger than 20". */
const MAX_BATCH = 20;

export interface RemoteEmbedderOptions {
  apiKey: string;
  /** Model id; defaults to `qwen3.7-text-embedding`. */
  model?: string;
  /** Vector width; defaults to 1024. Changing it needs a fresh index. */
  dim?: number;
  /** Override for a private gateway; defaults to the public compatible-mode URL. */
  endpoint?: string;
  /** Inputs per request, capped at the service's limit of 20. */
  batchSize?: number;
  /** Requests in flight per `embed` call. */
  concurrency?: number;
  /** Attempts per batch, including the first. */
  attempts?: number;
  /** Per-request timeout. */
  timeoutMs?: number;
  /** Defaults to the global `fetch`; a host behind a proxy can pass its own. */
  fetchImpl?: typeof fetch;
  /** Counters to fill in place, for a caller that owns the reporting object. */
  usage?: RemoteUsage;
}

/** What one process spent, for `/pi-tools-status` and the harness summary. */
export interface RemoteUsage {
  requests: number;
  cacheHits: number;
  tokens: number;
  retries: number;
  failures: number;
}

export interface RemoteEmbedder {
  /** Identity mixed into the corpus signature: model plus width. */
  id: string;
  embed: EmbedFn;
  usage: RemoteUsage;
}

interface EmbedResponse {
  data?: { index: number; embedding: number[] }[];
  usage?: { total_tokens?: number };
  message?: string;
}

function numberOr(value: string | undefined, fallback: number): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

/** Read the whole remote configuration out of an environment, with defaults. */
export function remoteOptionsFromEnv(
  env: NodeJS.ProcessEnv,
  apiKey: string,
): RemoteEmbedderOptions {
  return {
    apiKey,
    model: env.BAILIAN_EMBED_MODEL?.trim() || DEFAULT_REMOTE_MODEL,
    dim: Math.floor(numberOr(env.BAILIAN_EMBED_DIM, DEFAULT_REMOTE_DIM)),
    endpoint: env.BAILIAN_EMBED_URL?.trim() || BAILIAN_ENDPOINT,
    timeoutMs: numberOr(env.BAILIAN_EMBED_TIMEOUT_MS, 3000),
    // Interactive budget: one retry is worth ~300 ms of headroom, ten are not.
    attempts: 2,
  };
}

/**
 * A retry is only worth making for failures that can heal: rate limits, server
 * errors, and transport/timeout failures. A bad key or a bad model id will not.
 */
function retryable(status: number): boolean {
  return status === 0 || status === 429 || status >= 500;
}

export function createRemoteEmbedder(options: RemoteEmbedderOptions): RemoteEmbedder {
  const model = options.model ?? DEFAULT_REMOTE_MODEL;
  const dim = options.dim ?? DEFAULT_REMOTE_DIM;
  const endpoint = options.endpoint ?? BAILIAN_ENDPOINT;
  const batchSize = Math.min(Math.max(options.batchSize ?? MAX_BATCH, 1), MAX_BATCH);
  const concurrency = Math.max(options.concurrency ?? 2, 1);
  const attempts = Math.max(options.attempts ?? 2, 1);
  const timeoutMs = options.timeoutMs ?? 3000;
  const doFetch = options.fetchImpl ?? fetch;

  const cache = new Map<string, number[]>();
  const usage: RemoteUsage = options.usage ?? {
    requests: 0,
    cacheHits: 0,
    tokens: 0,
    retries: 0,
    failures: 0,
  };

  async function postOnce(input: readonly string[]): Promise<{ status: number; body: string }> {
    try {
      const response = await doFetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${options.apiKey}`,
        },
        body: JSON.stringify({
          model,
          input,
          dimensions: dim,
          encoding_format: "float",
        }),
        signal: AbortSignal.timeout(timeoutMs),
      });
      return { status: response.status, body: await response.text() };
    } catch (error) {
      // Transport failure or timeout; `status: 0` keeps it in the retry set.
      return { status: 0, body: error instanceof Error ? error.message : String(error) };
    }
  }

  async function embedBatch(batch: readonly string[]): Promise<number[][]> {
    for (let attempt = 1; ; attempt++) {
      usage.requests++;
      const { status, body } = await postOnce(batch);
      if (status === 200) {
        const parsed = JSON.parse(body) as EmbedResponse;
        usage.tokens += parsed.usage?.total_tokens ?? 0;
        const rows = [...(parsed.data ?? [])].sort((a, b) => a.index - b.index);
        if (rows.length !== batch.length) {
          throw new Error(`bailian returned ${rows.length} vectors for ${batch.length} inputs`);
        }
        return rows.map((row) => {
          if (row.embedding.length !== dim) {
            throw new Error(
              `bailian returned ${row.embedding.length}-d vectors, expected ${dim}; ` +
                "delete the index or set BAILIAN_EMBED_DIM to match",
            );
          }
          return row.embedding;
        });
      }
      if (attempt >= attempts || !retryable(status)) {
        usage.failures++;
        const detail = body.slice(0, 300);
        throw new Error(`bailian embed failed: HTTP ${status} ${detail}`);
      }
      usage.retries++;
      await new Promise((resolve) => setTimeout(resolve, 250 * 2 ** attempt));
    }
  }

  /**
   * Same contract as the local embedder. Vectors are re-normalized here: the
   * service returns unit length today, and a silent change to that would break
   * cosine-as-dot-product deeper in the index.
   */
  const embed: EmbedFn = async (texts) => {
    const out = new Array<number[]>(texts.length);
    // One request per distinct text: two tools can share a description, and the
    // service bills per input, not per unique input.
    const slots = new Map<string, number[]>();
    texts.forEach((text, index) => {
      const hit = cache.get(text);
      if (hit) {
        out[index] = hit;
        usage.cacheHits++;
        return;
      }
      const seen = slots.get(text);
      if (seen) seen.push(index);
      else slots.set(text, [index]);
    });

    const pending = [...slots].map(([text, indexes]) => ({ text, indexes }));
    const batches: (typeof pending)[] = [];
    for (let i = 0; i < pending.length; i += batchSize)
      batches.push(pending.slice(i, i + batchSize));

    let next = 0;
    const worker = async (): Promise<void> => {
      while (next < batches.length) {
        const batch = batches[next++];
        const vectors = await embedBatch(batch.map((item) => item.text));
        batch.forEach((item, position) => {
          const vector = vectors[position];
          const norm = Math.hypot(...vector);
          const unit = norm > 0 ? vector.map((value) => value / norm) : vector;
          cache.set(item.text, unit);
          for (const index of item.indexes) out[index] = unit;
        });
      }
    };
    await Promise.all(Array.from({ length: Math.min(concurrency, batches.length) }, worker));
    return out;
  };

  return { id: `bailian:${model}@${dim}`, embed, usage };
}
