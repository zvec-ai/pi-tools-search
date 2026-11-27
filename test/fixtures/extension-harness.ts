/**
 * Shared plumbing for the extension tests: a stub Pi session with the fixture
 * corpus registered, and the extension installed into it.
 *
 * Everything a test varies is passed as `options`, never through `process.env`:
 * the extension reads the environment when it is installed, so a variable set by
 * one test file would leak into the next one in the same worker.
 */
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ToolInfo } from "@earendil-works/pi-coding-agent";
import type { EmbedFn } from "../../src/model.ts";
import type { EmbedderBackend } from "../../src/backend.ts";
import { createPiStub, toolInfo, type PiStub } from "./pi-stub.ts";
import { FIXTURE_MODEL_ID, FIXTURE_TOOL_DEFS, createHashEmbedder } from "./tools.ts";

/** Every session `createSession` made, so `teardown` can close them in order. */
const live: Session[] = [];

export interface Session {
  pi: PiStub;
  /** The index store this session writes to; removed by `cleanup`. */
  storeDir: string;
}

export interface SessionOptions {
  /** Defaults to `["tool_search"]`, the state Pi is in once the tool is active. */
  activeTools?: string[];
  /** Defaults to the fixture corpus, every tool deferred. */
  allTools?: ToolInfo[];
  /** Defaults to the deterministic hashing embedder; no weights are downloaded. */
  embedFn?: EmbedFn;
  /** Share one store between sessions to exercise cache reuse. */
  storeDir?: string;
  /** Set false to skip the embedder entirely, as the BM25 mode does. */
  withEmbedder?: boolean;
  /** Select an embedder backend explicitly, e.g. one whose fetch is stubbed. */
  embedder?: EmbedderBackend;
  /** What the extension rebuilds with when that backend cannot embed. */
  fallbackEmbedder?: EmbedderBackend;
  /** How many signature stores to leave on disk; the extension's default is 5. */
  keepStores?: number;
  /** Rank with BM25 alone, the `PI_TOOLS_SEARCH=off` mode. */
  forceBm25?: boolean;
  /** How many tools a call loads when it omits `limit`; the extension's default is 8. */
  limit?: number;
  /** Index the second dense view over property names; on unless set false. */
  nameView?: boolean;
}

/** The fixture corpus as the host reports it: name, description, schema, namespace. */
export function fixtureToolInfos(exposure: ToolInfo["exposure"] = "deferred"): ToolInfo[] {
  return FIXTURE_TOOL_DEFS.map((tool) =>
    toolInfo(tool.name, {
      description: tool.description,
      parameters: tool.parameters as ToolInfo["parameters"],
      namespace: tool.namespace,
      exposure,
    }),
  );
}

export async function createSession(options: SessionOptions = {}): Promise<Session> {
  const install = (await import("../../src/index.ts")).default;
  const storeDir = options.storeDir ?? mkdtempSync(join(tmpdir(), "pi-tools-search-ext-"));
  const pi = createPiStub({
    allTools: options.allTools ?? fixtureToolInfos(),
    activeTools: options.activeTools ?? ["tool_search"],
  });
  install(pi.api, {
    storeDir,
    embedder: options.embedder,
    fallbackEmbedder: options.fallbackEmbedder,
    keepStores: options.keepStores,
    forceBm25: options.forceBm25,
    limit: options.limit,
    nameView: options.nameView,
    // An explicit backend already names its own model and embedder; injecting a
    // fixture embedder here would quietly replace it.
    index: options.embedder
      ? undefined
      : options.withEmbedder === false
        ? { modelId: FIXTURE_MODEL_ID }
        : { embedFn: options.embedFn ?? createHashEmbedder(), modelId: FIXTURE_MODEL_ID },
  });
  const session = { pi, storeDir };
  live.push(session);
  return session;
}

/**
 * Shuts every session down, then removes the stores they wrote.
 *
 * The order matters: a zvec collection keeps RocksDB flush threads behind it,
 * so deleting the directory out from under an open collection spews IO errors
 * on stderr even though nothing failed. Register this with `after`.
 */
export async function teardown(): Promise<void> {
  const sessions = live.splice(0, live.length);
  for (const { pi } of sessions) {
    await pi.emit("session_shutdown").catch(() => undefined);
  }
  // A shared store is passed in by more than one session; remove each once.
  for (const storeDir of new Set(sessions.map((session) => session.storeDir))) {
    rmSync(storeDir, { recursive: true, force: true });
  }
}
