/**
 * Benchmark adapter for the shipped Bailian client (`src/remote-embedder.ts`).
 *
 * The harness runs with the same client the extension ships, so the numbers in
 * `REPORT.md` §5.3 describe the code users would run — not a second, drifting
 * copy of it. Only the knobs differ: a benchmark batch is 20 documents against
 * a 30 s timeout, while an interactive query gets one input and a 3 s ceiling.
 *
 * Requires `BAILIAN_API_KEY`; the client is built on first use so a local-only
 * run never needs it.
 */
import {
  createRemoteEmbedder,
  DEFAULT_REMOTE_DIM,
  DEFAULT_REMOTE_MODEL,
} from "../src/remote-embedder.ts";
import type { RemoteEmbedder, RemoteUsage } from "../src/remote-embedder.ts";
import type { EmbedFn } from "../src/model.ts";

export const BAILIAN_MODEL = process.env.BAILIAN_EMBED_MODEL ?? DEFAULT_REMOTE_MODEL;
export const BAILIAN_DIM = Number(process.env.BAILIAN_EMBED_DIM ?? DEFAULT_REMOTE_DIM);

/** Request/token counters, so a summary can report what one run cost. */
export const bailianStats: RemoteUsage = {
  requests: 0,
  cacheHits: 0,
  tokens: 0,
  retries: 0,
  failures: 0,
};

let remote: RemoteEmbedder | null = null;

function getRemote(): RemoteEmbedder {
  if (remote) return remote;
  const apiKey = process.env.BAILIAN_API_KEY;
  if (!apiKey) throw new Error("BAILIAN_API_KEY is not set; the bailian embedder needs it");
  remote = createRemoteEmbedder({
    apiKey,
    model: BAILIAN_MODEL,
    dim: BAILIAN_DIM,
    endpoint: process.env.BAILIAN_EMBED_URL,
    // The service's hard limit, and enough parallelism to keep a 2,188-vector
    // build near 20 s instead of two minutes.
    batchSize: 20,
    concurrency: 4,
    attempts: 4,
    timeoutMs: 30_000,
    usage: bailianStats,
  });
  return remote;
}

/** Cached, batched, normalized: the same contract the local embedder honors. */
export const bailianEmbed: EmbedFn = (texts) => getRemote().embed(texts);
