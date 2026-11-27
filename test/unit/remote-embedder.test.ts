/**
 * The remote client, driven by a fake `fetch`: no network, no key, no waiting.
 *
 * What matters here is the contract the index relies on — batch ceiling, output
 * order, unit length, and which failures are worth retrying — not the vendor.
 */
import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  createRemoteEmbedder,
  remoteOptionsFromEnv,
  DEFAULT_REMOTE_DIM,
  DEFAULT_REMOTE_MODEL,
  type RemoteEmbedderOptions,
} from "../../src/remote-embedder.ts";

interface Call {
  url: string;
  authorization: string;
  model: string;
  input: string[];
  dimensions: number;
}

/** One canned server: records every request and answers through `respond`. */
function fakeFetch(respond: (call: Call, attempt: number) => Response): {
  fetchImpl: typeof fetch;
  calls: Call[];
} {
  const calls: Call[] = [];
  const fetchImpl = (async (url: string | URL | Request, init?: RequestInit) => {
    const body = JSON.parse(String(init?.body)) as {
      model: string;
      input: string[];
      dimensions: number;
    };
    const call: Call = {
      url: String(url),
      authorization: String((init?.headers as Record<string, string>).Authorization),
      model: body.model,
      input: body.input,
      dimensions: body.dimensions,
    };
    calls.push(call);
    return respond(call, calls.length);
  }) as typeof fetch;
  return { fetchImpl, calls };
}

/** A response whose i-th row is a one-hot vector, keyed by the input's prefix. */
function rowsResponse(call: Call, dimensions = 3, shuffle = false): Response {
  const rows = call.input.map((text, index) => ({
    index,
    embedding: Array.from({ length: dimensions }, (_, d) =>
      d === Number(text.replace(/\D/g, "") || 0) % dimensions ? 2 : 0,
    ),
  }));
  return new Response(
    JSON.stringify({
      data: shuffle ? [...rows].reverse() : rows,
      usage: { total_tokens: call.input.length * 7 },
    }),
    { status: 200 },
  );
}

function embedder(overrides: Partial<RemoteEmbedderOptions> = {}, fetchImpl: typeof fetch) {
  return createRemoteEmbedder({
    apiKey: "test-key",
    model: "qwen-test",
    dim: 3,
    fetchImpl,
    attempts: 2,
    ...overrides,
  });
}

describe("createRemoteEmbedder", () => {
  it("sends at most 20 inputs per request, whatever the caller passes", async () => {
    const { fetchImpl, calls } = fakeFetch((call) => rowsResponse(call));
    const texts = Array.from({ length: 45 }, (_, i) => `t${i}`);
    const vectors = await embedder({}, fetchImpl).embed(texts);
    assert.equal(vectors.length, 45);
    assert.deepEqual(
      calls.map((call) => call.input.length),
      [20, 20, 5],
      "the service rejects batches larger than 20",
    );
  });

  it("keeps input order when the rows arrive shuffled", async () => {
    const { fetchImpl } = fakeFetch((call) => rowsResponse(call, 3, true));
    const vectors = await embedder({}, fetchImpl).embed(["t0", "t1", "t2"]);
    assert.deepEqual(vectors[0], [1, 0, 0]);
    assert.deepEqual(vectors[1], [0, 1, 0]);
    assert.deepEqual(vectors[2], [0, 0, 1]);
  });

  it("normalizes to unit length, because the index treats cosine as a dot product", async () => {
    const { fetchImpl } = fakeFetch((call) => rowsResponse(call));
    const [vector] = await embedder({}, fetchImpl).embed(["t1"]);
    assert.equal(Math.hypot(...vector), 1);
  });

  it("sends model, dimensions, endpoint and bearer token", async () => {
    const { fetchImpl, calls } = fakeFetch((call) => rowsResponse(call));
    await embedder({ endpoint: "https://example.test/v1/embeddings" }, fetchImpl).embed(["t1"]);
    assert.equal(calls[0].url, "https://example.test/v1/embeddings");
    assert.equal(calls[0].model, "qwen-test");
    assert.equal(calls[0].dimensions, 3);
    assert.equal(calls[0].authorization, "Bearer test-key");
  });

  it("embeds a repeated text once, across calls as well as within one", async () => {
    const { fetchImpl, calls } = fakeFetch((call) => rowsResponse(call));
    const remote = embedder({}, fetchImpl);
    await remote.embed(["t1", "t1"]);
    await remote.embed(["t1", "t2"]);
    assert.deepEqual(
      calls.map((call) => call.input),
      [["t1"], ["t2"]],
    );
    assert.equal(remote.usage.cacheHits, 1, "the second call's t1 came from the cache");
  });

  it("retries a 429 and reports the extra attempt", async () => {
    let first = true;
    const { fetchImpl, calls } = fakeFetch((call) => {
      if (first) {
        first = false;
        return new Response("too many requests", { status: 429 });
      }
      return rowsResponse(call);
    });
    const remote = embedder({}, fetchImpl);
    const vectors = await remote.embed(["t1"]);
    assert.equal(vectors.length, 1);
    assert.equal(calls.length, 2);
    assert.equal(remote.usage.retries, 1);
    assert.equal(remote.usage.failures, 0);
  });

  it("gives up after the attempt budget and counts the failure", async () => {
    const { fetchImpl, calls } = fakeFetch(() => new Response("server on fire", { status: 503 }));
    const remote = embedder({}, fetchImpl);
    await assert.rejects(() => remote.embed(["t1"]), /HTTP 503/);
    assert.equal(calls.length, 2);
    assert.equal(remote.usage.failures, 1);
  });

  it("does not retry a rejected key or a bad model", async () => {
    const { fetchImpl, calls } = fakeFetch(
      () => new Response("Incorrect API key provided", { status: 401 }),
    );
    await assert.rejects(() => embedder({}, fetchImpl).embed(["t1"]), /HTTP 401/);
    assert.equal(calls.length, 1, "a 401 will not heal on a second try");
  });

  it("treats a transport failure as retryable, then throws with its message", async () => {
    let attempts = 0;
    const fetchImpl = (async () => {
      attempts++;
      throw new Error("connect ECONNREFUSED");
    }) as unknown as typeof fetch;
    await assert.rejects(() => embedder({}, fetchImpl).embed(["t1"]), /ECONNREFUSED/);
    assert.equal(attempts, 2);
  });

  it("rejects vectors whose width does not match the schema", async () => {
    const { fetchImpl } = fakeFetch(
      () =>
        new Response(JSON.stringify({ data: [{ index: 0, embedding: [1, 0] }] }), { status: 200 }),
    );
    await assert.rejects(() => embedder({}, fetchImpl).embed(["t1"]), /2-d vectors, expected 3/);
  });

  it("rejects a short response instead of silently misaligning rows", async () => {
    const { fetchImpl } = fakeFetch(
      () =>
        new Response(JSON.stringify({ data: [{ index: 0, embedding: [1, 0, 0] }] }), {
          status: 200,
        }),
    );
    await assert.rejects(() => embedder({}, fetchImpl).embed(["t1", "t2"]), /1 vectors for 2/);
  });

  it("keys its identity on model and width, so two widths cannot share a store", () => {
    const { fetchImpl } = fakeFetch((call) => rowsResponse(call));
    assert.equal(embedder({}, fetchImpl).id, "bailian:qwen-test@3");
    assert.equal(embedder({ dim: 8 }, fetchImpl).id, "bailian:qwen-test@8");
  });
});

describe("remoteOptionsFromEnv", () => {
  it("defaults to the measured model and width", () => {
    const options = remoteOptionsFromEnv({}, "k");
    assert.equal(options.model, DEFAULT_REMOTE_MODEL);
    assert.equal(options.dim, DEFAULT_REMOTE_DIM);
    assert.equal(options.attempts, 2);
    assert.equal(options.timeoutMs, 3000);
  });

  it("takes overrides and ignores nonsense", () => {
    const options = remoteOptionsFromEnv(
      {
        BAILIAN_EMBED_MODEL: "text-embedding-v4",
        BAILIAN_EMBED_DIM: "512",
        BAILIAN_EMBED_URL: "https://example.test/embeddings",
        BAILIAN_EMBED_TIMEOUT_MS: "nope",
      },
      "k",
    );
    assert.equal(options.model, "text-embedding-v4");
    assert.equal(options.dim, 512);
    assert.equal(options.endpoint, "https://example.test/embeddings");
    assert.equal(options.timeoutMs, 3000);
    assert.equal(options.apiKey, "k");
  });
});
