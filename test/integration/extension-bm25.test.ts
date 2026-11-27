/**
 * The `PI_TOOLS_SEARCH=off` mode, used here through `forceBm25`: ranking goes
 * through the bundled BM25 ranker, no zvec collection is created, and no
 * embedder is ever supplied — which is the point of the mode.
 */
import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import { after, describe, it } from "node:test";
import { createSession, fixtureToolInfos, teardown } from "../fixtures/extension-harness.ts";

after(teardown);

/** This mode is handed no embedder at all, which is part of what it asserts. */
const session = (activeTools = ["tool_search"]) =>
  createSession({ activeTools, withEmbedder: false, forceBm25: true });

describe("BM25-only mode", () => {
  it("ranks with BM25 and says so", async () => {
    const { pi } = await session();
    const result = await pi.callTool("tool_search", {
      query: "send an email message to a recipient",
      limit: 3,
    });
    const details = result.details as { loaded: string[]; backend: string };
    assert.equal(details.backend, "bm25");
    assert.equal(details.loaded[0], "send_email");
    // BM25 only scores documents that share a term with the query, so it can
    // legitimately return fewer than the limit.
    assert.ok(details.loaded.length <= 3);
  });

  it("still matches a Chinese query, which is why this ranker exists", async () => {
    const { pi } = await session();
    const result = await pi.callTool("tool_search", { query: "给钉钉群发送一条消息", limit: 1 });
    assert.equal((result.details as { loaded: string[] }).loaded[0], "send_dingtalk_message");
  });

  it("writes no index at all", async () => {
    const { pi, storeDir } = await session();
    await pi.callTool("tool_search", { query: "search chat messages" });
    assert.deepEqual(readdirSync(storeDir), []);
  });

  it("reports the mode from pi-tools-status without touching an index", async () => {
    const { pi } = await session();
    const messages = await pi.runCommand("pi-tools-status");
    assert.match(messages[0], /BM25 mode \(dense channel off\)/);
    assert.match(messages[0], /12 searchable, 12 not loaded/);
  });

  it("reports nothing to search when every tool is already declared", async () => {
    const { pi } = await session([]);
    pi.allTools = fixtureToolInfos("direct");
    const messages = await pi.runCommand("pi-tools-status");
    assert.match(messages[0], /0 searchable, 0 not loaded/);
  });
});
