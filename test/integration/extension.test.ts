/**
 * The extension against a stub Pi: the contract it registers, the tools it
 * activates, and the index lifecycle across a session.
 *
 * This runs in the default hybrid mode with the fixture embedder injected, so it
 * exercises the real zvec path without downloading model weights. Other modes
 * are reached through `createSession` options rather than `process.env`, so a
 * file can cover more than one of them.
 */
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, readdirSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, describe, it } from "node:test";
import { toolInfo } from "../fixtures/pi-stub.ts";
import {
  createSession as session,
  fixtureToolInfos,
  teardown,
} from "../fixtures/extension-harness.ts";

after(teardown);

/** Index directories, ignoring the `.meta.json` sidecar files. */
function indexDirs(storeDir: string): string[] {
  return readdirSync(storeDir).filter((name) => !name.endsWith(".meta.json"));
}

describe("registration", () => {
  it("registers tool_search under Pi's contract for the built-in tool", async () => {
    const { pi } = await session();
    const tool = pi.tool("tool_search");
    assert.equal(tool.exposure, "model-only");
    assert.equal(tool.defaultActive, false);
    assert.equal(tool.reachesTools?.({}), "all");
    assert.ok(tool.promptSnippet && tool.promptSnippet.length > 0);
    assert.match(tool.description ?? "", /tool_search/);
    assert.deepEqual(Object.keys(tool.parameters as Record<string, unknown>).sort(), [
      "properties",
      "required",
      "type",
    ]);
  });

  it("registers the pi-tools-status command", async () => {
    const { pi } = await session();
    assert.ok(pi.commands.has("pi-tools-status"));
  });

  it("listens to the session lifecycle", async () => {
    const { pi } = await session();
    for (const event of ["session_start", "session_shutdown"]) {
      assert.equal(pi.events.get(event)?.length, 1, `expected one ${event} handler`);
    }
  });
});

describe("session_start", () => {
  it("activates tool_search when there is something to search", async () => {
    const { pi } = await session({ activeTools: ["read"] });
    await pi.emit("session_start");
    assert.deepEqual(pi.activeTools, ["read", "tool_search"]);
  });

  it("leaves the active set alone when every tool is already declared", async () => {
    const { pi } = await session({ allTools: fixtureToolInfos("direct"), activeTools: ["read"] });
    await pi.emit("session_start");
    assert.deepEqual(pi.activeTools, ["read"]);
    assert.deepEqual(pi.activeToolCalls, []);
  });

  it("does not activate tool_search twice", async () => {
    const { pi } = await session();
    await pi.emit("session_start");
    await pi.emit("session_start");
    assert.deepEqual(pi.activeTools, ["tool_search"]);
    assert.deepEqual(pi.activeToolCalls, []);
  });
});

describe("tool_search", () => {
  it("loads the best matches and reports the hybrid backend", async () => {
    const { pi } = await session();
    const result = await pi.callTool("tool_search", {
      query: "send an email message to a recipient",
    });
    const details = result.details as { loaded: string[]; backend: string; ms: number };
    assert.equal(details.backend, "zvec-hybrid");
    assert.equal(details.loaded[0], "send_email");
    assert.ok(details.loaded.length <= 8);
    assert.ok(details.ms >= 0);
    assert.match(result.content[0].text, /^Loaded \d+ tools?\./);
    assert.match(result.content[0].text, /send_email/);
    assert.deepEqual(pi.activeTools, ["tool_search", ...details.loaded]);
  });

  it("finds a tool whose description is Chinese", async () => {
    const { pi } = await session();
    const result = await pi.callTool("tool_search", { query: "给钉钉群发送一条消息", limit: 1 });
    const details = result.details as { loaded: string[] };
    assert.equal(details.loaded[0], "send_dingtalk_message");
  });

  it("never reloads a tool that is already active", async () => {
    const { pi } = await session({ activeTools: ["tool_search", "send_email"] });
    const result = await pi.callTool("tool_search", {
      query: "send an email message to a recipient",
    });
    const details = result.details as { loaded: string[] };
    assert.ok(!details.loaded.includes("send_email"));
    assert.deepEqual(pi.activeTools, ["tool_search", "send_email", ...details.loaded]);
  });

  it("keeps what a search running alongside it loaded", async () => {
    const { pi } = await session();
    const search = pi.tool("tool_search");
    // Both calls read the active set before either writes it back, so a write
    // from a stale snapshot would drop the other call's tool.
    const results = await Promise.all([
      search.execute("call-a", { query: "send an email", limit: 1 }),
      search.execute("call-b", { query: "search chat messages", limit: 1 }),
    ]);
    const loaded = results.flatMap((result) => (result.details as { loaded: string[] }).loaded);
    assert.equal(loaded.length, 2);
    assert.equal(new Set(loaded).size, 2, "two different queries, two tools");
    for (const name of loaded) {
      assert.ok(pi.activeTools.includes(name), `${name} was dropped by the other search`);
    }
  });

  it("honours the requested limit", async () => {
    const { pi } = await session();
    const result = await pi.callTool("tool_search", { query: "search chat messages", limit: 2 });
    assert.equal((result.details as { loaded: string[] }).loaded.length, 2);
  });

  it("falls back to the default limit for an unusable one", async () => {
    const { pi } = await session();
    const result = await pi.callTool("tool_search", { query: "search chat messages", limit: -3 });
    const loaded = (result.details as { loaded: string[] }).loaded;
    assert.ok(loaded.length > 2 && loaded.length <= 8);
  });

  it("rejects an empty query", async () => {
    const { pi } = await session();
    await assert.rejects(() => pi.callTool("tool_search", { query: "   " }), /query/);
  });

  it("reports no match when nothing is searchable", async () => {
    const { pi } = await session({ allTools: fixtureToolInfos("direct") });
    const result = await pi.callTool("tool_search", { query: "send an email" });
    assert.equal(result.content[0].text, "No matching tools found.");
    assert.deepEqual((result.details as { loaded: string[] }).loaded, []);
    assert.equal((result.details as { backend: string }).backend, "none");
  });

  it("lists one line per loaded tool, taken from its description", async () => {
    const { pi } = await session();
    const result = await pi.callTool("tool_search", { query: "github repository", limit: 3 });
    const lines = result.content[0].text.split("\n").slice(1);
    assert.equal(lines.length, 3);
    for (const line of lines) assert.match(line, /^- [a-z_]+: .+/);
  });
});

describe("index lifecycle", () => {
  it("keys one store on the corpus, not on the query or the active set", async () => {
    const storeDir = mkdtempSync(join(tmpdir(), "pi-tools-search-ext-"));
    const { pi } = await session({ storeDir });
    const corpus = pi.allTools;

    await pi.callTool("tool_search", { query: "send an email" });
    await pi.callTool("tool_search", { query: "search chat messages" });
    assert.equal(indexDirs(storeDir).length, 1, "two queries over one corpus share one index");

    // A tool appearing later — an MCP server finishing its connection — is a new
    // corpus, so it gets a store of its own.
    pi.allTools = [...pi.allTools, toolInfo("late_tool", { description: "Arrived late" })];
    await pi.callTool("tool_search", { query: "late tool" });
    assert.equal(indexDirs(storeDir).length, 2);

    // The late server disconnects again: the corpus is back to what it was, and
    // that store is still open. Reuse it rather than opening the same directory
    // a second time — or rebuilding over a handle that still points at it.
    pi.allTools = corpus;
    pi.activeTools = ["tool_search"];
    const result = await pi.callTool("tool_search", { query: "send an email", limit: 1 });
    assert.equal((result.details as { loaded: string[] }).loaded[0], "send_email");
    assert.equal(indexDirs(storeDir).length, 2, "the earlier store is reused, not rebuilt");
  });

  it("never prunes a store it still has open, even over the limit", async () => {
    const storeDir = mkdtempSync(join(tmpdir(), "pi-tools-search-ext-"));
    const { pi } = await session({ storeDir, keepStores: 1 });
    await pi.callTool("tool_search", { query: "send an email" });
    pi.allTools = [...pi.allTools, toolInfo("late_tool", { description: "Arrived late" })];
    await pi.callTool("tool_search", { query: "late tool" });
    assert.equal(indexDirs(storeDir).length, 2, "both stores are still in use here");
  });

  it("prunes all but the newest stores when a later session opens one", async () => {
    const storeDir = mkdtempSync(join(tmpdir(), "pi-tools-search-ext-"));
    const first = await session({ storeDir });
    await first.pi.callTool("tool_search", { query: "send an email" });
    await first.pi.emit("session_shutdown");
    const [older] = indexDirs(storeDir);

    const grown = [...fixtureToolInfos(), toolInfo("late_tool", { description: "Arrived late" })];
    const second = await session({ storeDir, allTools: grown });
    await second.pi.callTool("tool_search", { query: "late tool" });
    await second.pi.emit("session_shutdown");
    const newer = indexDirs(storeDir).find((name) => name !== older);
    assert.ok(newer, "a second corpus got a store of its own");

    // Both sit inside the grace window a sweep honours, so age them first —
    // `older` an hour further back, which is what decides who survives.
    utimesSync(join(storeDir, older), 3600, 3600);
    utimesSync(join(storeDir, newer), 7200, 7200);

    const third = await session({ storeDir, allTools: grown, keepStores: 1 });
    await third.pi.callTool("tool_search", { query: "late tool" });
    await new Promise((resolve) => setImmediate(resolve));

    assert.deepEqual(indexDirs(storeDir), [newer]);
    assert.ok(!existsSync(join(storeDir, `${older}.meta.json`)), "the sidecar goes with it");
  });

  it("sweeps a sidecar whose store directory never appeared", async () => {
    const storeDir = mkdtempSync(join(tmpdir(), "pi-tools-search-ext-"));
    const first = await session({ storeDir });
    await first.pi.callTool("tool_search", { query: "send an email" });
    await first.pi.emit("session_shutdown");

    // A build interrupted between writing the meta file and the directory leaves
    // this behind. The sweep lists directories, so nothing else would find it.
    const orphan = join(storeDir, "index-0orphan.meta.json");
    writeFileSync(orphan, "{}");
    utimesSync(orphan, 3600, 3600);

    const grown = [...fixtureToolInfos(), toolInfo("late_tool", { description: "Arrived late" })];
    const second = await session({ storeDir, allTools: grown });
    await second.pi.callTool("tool_search", { query: "late tool" });
    await new Promise((resolve) => setImmediate(resolve));

    assert.ok(!existsSync(orphan), "the orphan sidecar is gone");
  });

  it("reuses the persisted index in a later session over the same corpus", async () => {
    const storeDir = mkdtempSync(join(tmpdir(), "pi-tools-search-ext-"));

    const first = await session({ storeDir });
    await first.pi.callTool("tool_search", { query: "send an email" });
    await first.pi.emit("session_shutdown");
    assert.equal(indexDirs(storeDir).length, 1);

    const second = await session({ storeDir });
    const result = await second.pi.callTool("tool_search", {
      query: "send an email message to a recipient",
      limit: 1,
    });
    assert.equal((result.details as { loaded: string[] }).loaded[0], "send_email");
    assert.equal(indexDirs(storeDir).length, 1, "the second session opened what the first wrote");
  });

  it("rebuilds after shutdown rather than reusing a closed collection", async () => {
    const { pi } = await session();
    // Load one tool first, so the index exists and shutdown has something to
    // close. `limit: 1` matters: the fixture corpus is twelve tools wide and a
    // default call would activate eight of them.
    const first = await pi.callTool("tool_search", {
      query: "execute a read-only sql query",
      limit: 1,
    });
    assert.equal((first.details as { loaded: string[] }).loaded[0], "run_sql");

    await pi.emit("session_shutdown");

    const second = await pi.callTool("tool_search", {
      query: "给钉钉群发送一条消息",
      limit: 1,
    });
    const details = second.details as { loaded: string[]; backend: string };
    assert.equal(details.loaded[0], "send_dingtalk_message");
    assert.equal(details.backend, "zvec-hybrid");
  });

  it("survives a shutdown that never built an index", async () => {
    const { pi } = await session();
    await pi.emit("session_shutdown");
    assert.deepEqual(pi.activeTools, ["tool_search"]);
  });
});

describe("pi-tools-status", () => {
  it("says the index has not been built yet", async () => {
    const { pi } = await session();
    const messages = await pi.runCommand("pi-tools-status");
    assert.equal(messages.length, 1);
    assert.match(messages[0], /index not built yet/);
    assert.match(messages[0], /12 searchable/);
  });

  it("reports the backend, the corpus size, and the store path", async () => {
    const { pi, storeDir } = await session();
    await pi.callTool("tool_search", { query: "send an email" });
    const messages = await pi.runCommand("pi-tools-status");
    assert.match(messages[0], /zvec hybrid d0\.2\/n0\.4\/s0\.4/);
    assert.match(messages[0], /Indexed 12 tools/);
    assert.ok(messages[0].includes(storeDir), "names the store it is using");
    assert.match(messages[0], /\d+ of 12 searchable tools not loaded/);
  });
});
