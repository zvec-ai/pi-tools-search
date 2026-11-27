/**
 * The config file end to end: `<agent dir>/pi-tools-search/config.json` is
 * what selects the remote backend and supplies the key, with the environment
 * still winning.
 *
 * `PI_CODING_AGENT_DIR` points at a throwaway directory, and a stubbed `fetch`
 * stands in for Bailian, so nothing here needs a real key or a network.
 */
import assert from "node:assert/strict";
import { chmodSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, it } from "node:test";
import type { ToolInfo } from "@earendil-works/pi-coding-agent";
import { configPath } from "../../src/config.ts";
import type { EmbedFn } from "../../src/model.ts";
import { fixtureToolInfos } from "../fixtures/extension-harness.ts";
import { createPiStub, type PiStub } from "../fixtures/pi-stub.ts";
import { createHashEmbedder } from "../fixtures/tools.ts";

const DIM = 64;
const hash: EmbedFn = createHashEmbedder(DIM);

const originalFetch = globalThis.fetch;
const originalAgentDir = process.env.PI_CODING_AGENT_DIR;
const roots: string[] = [];

/** One request as the stub saw it. */
interface Recorded {
  authorization: string;
  model: string;
  dimensions: number;
  input: string[];
}

function stubBailian(): Recorded[] {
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

/** A throwaway agent directory holding one `config.json`. */
function agentDirWith(config: unknown): string {
  const dir = mkdtempSync(join(tmpdir(), "zvec-config-agent-"));
  roots.push(dir);
  const path = configPath(dir);
  mkdirSync(join(dir, "pi-tools-search"), { recursive: true });
  writeFileSync(path, JSON.stringify(config));
  // Owner-only, like a key file should be; the permission warning has its own test.
  chmodSync(path, 0o600);
  return dir;
}

/** Install the extension against the fixture corpus; no model, no network. */
async function install(): Promise<{ pi: PiStub; storeDir: string }> {
  const extend = (await import("../../src/index.ts")).default;
  const storeDir = mkdtempSync(join(tmpdir(), "zvec-config-store-"));
  roots.push(storeDir);
  const pi = createPiStub({
    allTools: fixtureToolInfos(),
    activeTools: ["tool_search"],
  });
  extend(pi.api, { storeDir });
  return { pi, storeDir };
}

beforeEach(() => {
  globalThis.fetch = originalFetch;
  // A key exported in the developer's shell outranks the file under test, so
  // start clean instead of relying on the previous test's teardown.
  delete process.env.BAILIAN_API_KEY;
});

afterEach(async () => {
  globalThis.fetch = originalFetch;
  if (originalAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
  else process.env.PI_CODING_AGENT_DIR = originalAgentDir;
  delete process.env.BAILIAN_API_KEY;
  for (const dir of roots.splice(0, roots.length)) rmSync(dir, { recursive: true, force: true });
});

describe("config file", () => {
  it("selects the remote backend and supplies the key", async () => {
    const agentDir = agentDirWith({
      embedder: "bailian",
      apiKey: "sk-from-file",
      model: "qwen3.7-text-embedding",
      dim: DIM,
      timeoutMs: 500,
    });
    process.env.PI_CODING_AGENT_DIR = agentDir;

    const calls = stubBailian();
    const { pi } = await install();
    const result = await pi.callTool("tool_search", { query: "execute a read-only sql query" });

    assert.ok(
      (result.details?.loaded as string[]).includes("run_sql"),
      `expected run_sql in ${JSON.stringify(result.details?.loaded)}`,
    );
    assert.equal(calls[0].authorization, "Bearer sk-from-file");
    assert.equal(calls[0].dimensions, DIM);

    const status = (await pi.runCommand("pi-tools-status")).join("\n");
    assert.match(status, /\(remote, BAILIAN\)/);
    assert.ok(
      status.includes(`Key: ${configPath(agentDir)}`),
      `status should name the file the key came from:\n${status}`,
    );
    await pi.emit("session_shutdown");
  });

  it("lets the environment override the key in the file", async () => {
    const agentDir = agentDirWith({ embedder: "bailian", apiKey: "sk-from-file", dim: DIM });
    process.env.PI_CODING_AGENT_DIR = agentDir;
    process.env.BAILIAN_API_KEY = "sk-from-env";

    const calls = stubBailian();
    const { pi } = await install();
    await pi.callTool("tool_search", { query: "archive a chat conversation" });

    assert.equal(calls[0].authorization, "Bearer sk-from-env");
    const status = (await pi.runCommand("pi-tools-status")).join("\n");
    assert.match(status, /Key: BAILIAN_API_KEY/);
    await pi.emit("session_shutdown");
  });

  it("stays local when the file only holds a key but not the switch", async () => {
    // A key alone must not move anything off-box: sending every tool description
    // to a provider is a decision, not a side effect of having a credential.
    const agentDir = agentDirWith({ apiKey: "sk-from-file" });
    process.env.PI_CODING_AGENT_DIR = agentDir;

    const tools: ToolInfo[] = fixtureToolInfos();
    const storeDir = mkdtempSync(join(tmpdir(), "zvec-config-store-"));
    roots.push(storeDir);
    const pi = createPiStub({ allTools: tools, activeTools: ["tool_search"] });
    const extend = (await import("../../src/index.ts")).default;
    extend(pi.api, {
      storeDir,
      index: { modelId: "fixture/config", embedFn: hash },
    });

    await pi.callTool("tool_search", { query: "send an email" });
    const status = (await pi.runCommand("pi-tools-status")).join("\n");
    assert.match(status, /\(local\)/);
    assert.doesNotMatch(status, /Key:/);
    await pi.emit("session_shutdown");
  });
});
