/**
 * The remote backend end to end: a stubbed `fetch` stands in for Bailian, so the
 * real client, its batching, the query instruction and the weight table all run
 * — without a key, a network, or a downloaded model.
 *
 * The stub answers with the fixture's hashing embedder, which keeps the ranking
 * meaningful: the fixture corpus and the fixture queries are built for it.
 */
import assert from "node:assert/strict";
import { afterEach, beforeEach, describe, it } from "node:test";
import { selectBackend, localBackend, type EmbedderBackend } from "../../src/backend.ts";
import { createSession, teardown } from "../fixtures/extension-harness.ts";
import { FIXTURE_MODEL_ID, createHashEmbedder } from "../fixtures/tools.ts";

const DIM = 64;
const hash = createHashEmbedder(DIM);
const INSTRUCTION = "Instruct:";

interface Recorded {
  authorization: string;
  model: string;
  dimensions: number;
  input: string[];
}

/** Replace `fetch` for the duration of a test; returns the request log. */
function stubBailian(behaviour: { fail?: Error } = {}): Recorded[] {
  const calls: Recorded[] = [];
  globalThis.fetch = (async (_url: string | URL | Request, init?: RequestInit) => {
    const body = JSON.parse(String(init?.body)) as {
      model: string;
      input: string[];
      dimensions: number;
    };
    calls.push({
      authorization: String((init?.headers as Record<string, string>).Authorization),
      model: body.model,
      dimensions: body.dimensions,
      input: body.input,
    });
    if (behaviour.fail) throw behaviour.fail;
    const vectors = await hash(body.input);
    return new Response(
      JSON.stringify({
        data: vectors.map((embedding, index) => ({ index, embedding })),
        usage: { total_tokens: body.input.length },
      }),
      { status: 200 },
    );
  }) as typeof fetch;
  return calls;
}

function remoteBackend(): EmbedderBackend {
  return selectBackend({
    PI_TOOLS_SEARCH_EMBEDDER: "bailian",
    BAILIAN_API_KEY: "sk-test-key",
    BAILIAN_EMBED_DIM: String(DIM),
    BAILIAN_EMBED_TIMEOUT_MS: "500",
  });
}

const originalFetch = globalThis.fetch;

beforeEach(() => {
  globalThis.fetch = originalFetch;
});

afterEach(async () => {
  globalThis.fetch = originalFetch;
  await teardown();
});

describe("remote embedder backend", () => {
  it("indexes and ranks through the HTTP client", async () => {
    const calls = stubBailian();
    const session = await createSession({ embedder: remoteBackend() });

    const result = await session.pi.callTool("tool_search", {
      query: "execute a read-only sql query",
    });
    assert.equal(result.details?.backend, "zvec-hybrid");
    assert.ok(
      (result.details?.loaded as string[]).includes("run_sql"),
      `expected run_sql in ${JSON.stringify(result.details?.loaded)}`,
    );

    // Corpus: 20 tools × two dense views, 20 inputs per request.
    const corpusCalls = calls.filter((call) => !call.input.some((t) => t.startsWith(INSTRUCTION)));
    assert.ok(corpusCalls.length >= 2, "the whole corpus went through the service");
    assert.ok(
      corpusCalls.every((call) => call.input.length <= 20),
      "the service rejects batches larger than 20",
    );
    assert.equal(calls[0].authorization, "Bearer sk-test-key");
    assert.equal(calls[0].model, "qwen3.7-text-embedding");
    assert.equal(calls[0].dimensions, DIM);
  });

  it("puts the instruction on the query only, never on a document", async () => {
    const calls = stubBailian();
    const session = await createSession({ embedder: remoteBackend() });
    await session.pi.callTool("tool_search", { query: "email my manager about the login bug" });

    const queryCalls = calls.filter((call) => call.input.some((t) => t.startsWith(INSTRUCTION)));
    assert.equal(queryCalls.length, 1, "one query embedding, not one per dense field");
    assert.equal(queryCalls[0].input.length, 1);
    assert.match(queryCalls[0].input[0], /^Instruct: Given a user request[\s\S]*\nQuery: /);
    assert.ok(queryCalls[0].input[0].endsWith("email my manager about the login bug"));
    const documents = calls.filter((call) => call.input.some((t) => !t.startsWith(INSTRUCTION)));
    assert.ok(documents.length > 0);
  });

  it("reports the remote embedder, its weights and its spend in pi-tools-status", async () => {
    stubBailian();
    const session = await createSession({ embedder: remoteBackend() });
    await session.pi.callTool("tool_search", { query: "archive a chat conversation" });

    const messages = await session.pi.runCommand("pi-tools-status");
    const text = messages.join("\n");
    assert.match(
      messages[0],
      /zvec hybrid d0\.7\/n0\.15\/s0\.15/,
      "the remote weights are recorded",
    );
    assert.match(text, /Embedder: bailian:qwen3\.7-text-embedding@64 \(remote, BAILIAN\)/);
    assert.match(text, /Remote: \d+ requests, \d+ tokens/);
  });

  it("rebuilds with the local model when the service is unreachable", async () => {
    stubBailian({ fail: new Error("injected network partition") });
    const session = await createSession({
      embedder: remoteBackend(),
      fallbackEmbedder: {
        ...localBackend(),
        modelId: FIXTURE_MODEL_ID,
        embedFn: createHashEmbedder(),
      },
    });

    const result = await session.pi.callTool("tool_search", {
      query: "execute a read-only sql query",
    });
    assert.equal(result.details?.backend, "zvec-hybrid", "the session keeps a dense channel");
    assert.ok((result.details?.loaded as string[]).includes("run_sql"));

    const status = (await session.pi.runCommand("pi-tools-status")).join("\n");
    assert.match(status, new RegExp(`Embedder: ${FIXTURE_MODEL_ID} \\(local\\)`));
    assert.match(status, /zvec hybrid d0\.2\/n0\.4\/s0\.4/);
  });

  it("degrades to BM25 instead of throwing when the network dies mid-session", async () => {
    stubBailian();
    const session = await createSession({ embedder: remoteBackend() });
    const first = await session.pi.callTool("tool_search", {
      query: "execute a read-only sql query",
    });
    assert.equal(first.details?.backend, "zvec-hybrid");

    stubBailian({ fail: new Error("connection reset") });
    const second = await session.pi.callTool("tool_search", {
      query: "email my manager about the login bug",
    });
    assert.ok((second.details?.loaded as string[]).length > 0, "a dead network still answers");
  });
});
