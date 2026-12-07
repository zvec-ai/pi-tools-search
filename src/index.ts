/**
 * zvec-backed replacement for Pi's built-in `tool_search`.
 *
 * Pi ships a BM25 tool_search: an Okapi ranker over name, namespace and
 * description, ordered by exact-name hit, then by how many distinct query
 * terms were covered, then by score. This extension registers the same tool
 * name with the same contract — `model-only` exposure,
 * `reachesTools: "all"`, and matching semantics — but ranks with zvec's
 * weighted hybrid over two dense views (0.20 full + 0.40 property names) and a
 * native full-text index (0.40).
 *
 * Same contract, different ranker. Nothing about the agent loop changes, and
 * nothing about the query changes either: like Pi's own `tool_search`, the
 * ranker reads the `query` argument the model wrote, which is the one text both
 * rankers can see.
 *
 * Env knobs, all read when the extension is installed (a later session picks up
 * a change; nothing here is snapshotted at import):
 *   PI_TOOLS_SEARCH=off               rank with the BM25 fallback instead (A/B baseline)
 *   PI_TOOLS_SEARCH_NAME_VIEW=0       build only the full-document dense view and fuse
 *                                     0.5/0.5, the pre-v3 behavior; the second view is
 *                                     on by default (+2.1pp R@1, ~+1.6 MB of vectors)
 *   PI_TOOLS_SEARCH_LIMIT             default result count (default 8, Pi's default)
 *   PI_TOOLS_SEARCH_DIR               where to keep the index (default: <agent dir>/pi-tools-search)
 *   PI_TOOLS_SEARCH_KEEP              how many index stores to leave on disk (default 5,
 *                                     `0` keeps them all)
 *   EMBED_MODEL                       which local model to embed with: `bekko`
 *                                     (default), `potion`, `minilm`, `gemma`, `qwen3`, or
 *                                     any transformers.js repo id — see `src/model.ts`
 *   PI_TOOLS_SEARCH_MODEL_CACHE       where to keep model weights
 *   HF_MIRROR=1                       download weights from hf-mirror.com
 *
 * The five local models differ in more than width, and the extension carries
 * the difference as configuration (§5.5): bekko (the default) and potion-code
 * are static token tables (both 256-d — 52 MB and 34 MB of weights, no
 * transformer at all),
 * Qwen3 wants a task instruction on the query and last-token pooling,
 * EmbeddingGemma wants a prompt on the document as well as the query — and that
 * document prefix is part of the store key, because it changes every vector in
 * it.
 *
 * Optional remote embedder. Everything above runs on this machine; setting
 * `PI_TOOLS_SEARCH_EMBEDDER=bailian` swaps the dense side for Alibaba Cloud
 * Model Studio (`qwen3.7-text-embedding`, 1024-d), which measured +11.75pp R@1
 * on the BFCL corpus but sends every tool description and query off-box and adds
 * a round trip per query:
 *
 *   PI_TOOLS_SEARCH_EMBEDDER=bailian  opt in; the local model stays the default
 *   BAILIAN_API_KEY                  required for that backend
 *   BAILIAN_EMBED_MODEL              default qwen3.7-text-embedding
 *   BAILIAN_EMBED_DIM                default 1024 (baked into the store schema)
 *   BAILIAN_EMBED_URL                gateway override (OpenAI-compatible /embeddings)
 *   BAILIAN_EMBED_TIMEOUT_MS         default 3000 per request, one retry
 *
 * A remote index lives under its own signature, so switching back and forth
 * keeps both stores; if the service cannot be reached at build time the session
 * rebuilds with the local model rather than dropping the dense channel.
 *
 * One packaging note: transformers.js 3.8.x pinned onnxruntime-node 1.21.0,
 * which aborts (`mutex lock failed`) in a native destructor on process.exit on
 * macOS. We require transformers.js ^4.3.2, whose onnxruntime-node 1.30.0 pin is
 * free of that bug. A root-level `overrides` entry cannot fix this for consumers:
 * npm ignores a dependency's `overrides`, and Pi installs this package as a
 * dependency of its own `pi-extensions` root, so the floor has to live in the
 * dependency range itself. `npm run smoke` ends in process.exit and catches a
 * regression.
 */
import { readdirSync, rmSync, statSync } from "node:fs";
import { join } from "node:path";
import { type ExtensionAPI, getAgentDir } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { bm25Rank, type RankMatch } from "./bm25.ts";
import { keySource, loadConfig, mergeEnv } from "./config.ts";
import { createCorpusMemo, isSearchable } from "./corpus.ts";
import { ZvecToolIndex, storeSignature, type IndexBuildOptions } from "./zvec-index.ts";
import { type ToolDocument } from "./signature.ts";
import { localBackend, selectBackend, type EmbedderBackend } from "./backend.ts";

const TOOL_SEARCH_NAME = "tool_search";
const DEFAULT_LIMIT = 8;
/** How many signature stores to leave on disk; `PI_TOOLS_SEARCH_KEEP` overrides. */
const DEFAULT_KEEP_STORES = 5;
/**
 * A store touched this recently is left alone even when it is over the limit:
 * another process may be inserting into it right now, and deleting a directory
 * mid-build costs that session its dense channel.
 */
const PRUNE_GRACE_MS = 60_000;
/** `index-<signature>`, the signature being a base36 FNV-1a digest. */
const STORE_DIR = /^index-[0-9a-z]+$/;
/** The sidecar written next to each store directory. */
const META_FILE = /^index-[0-9a-z]+\.meta\.json$/;

/**
 * How many candidates each channel contributes before the caller's `limit` is
 * applied.
 *
 * This is a recall knob, not only a safety margin. The fused order is a weighted
 * sum of two independently normalized lists, so a tool that both channels rank
 * around 20th still merges near the top — while a tool that is outside the pool
 * cannot come back at all. On the BFCL v3 corpus the pool is worth +1.6pp R@8,
 * +1.3pp R@4 and +1.6pp R@1 over `limit * 2` (16); the curves are flat past 64.
 * It is not a latency knob: the extra ~+1ms p50 is inside this machine's
 * run-to-run noise (see `benchmarks/REPORT.md` §5).
 */
const CANDIDATE_POOL = 64;

/** Over-fetch so already-active tools do not eat the caller's limit. */
function overFetch(limit: number, activeCount: number): number {
  return Math.max(limit * 2, limit + activeCount, CANDIDATE_POOL);
}

function firstLine(text: string): string {
  return text.trim().split(/\r?\n/)[0] ?? "";
}

/** `PI_TOOLS_SEARCH_LIMIT`: the default result count, clamped to a positive integer. */
function parseLimit(value: string | undefined): number {
  const parsed = Number(value);
  return Number.isInteger(parsed) && parsed > 0 ? parsed : DEFAULT_LIMIT;
}

/** `PI_TOOLS_SEARCH=off` ranks with BM25 alone and never builds an index. */
function isBm25Only(value: string | undefined): boolean {
  return value?.trim().toLowerCase() === "off";
}

/** `PI_TOOLS_SEARCH_KEEP`, clamped to a whole number of stores. */
function parseKeepStores(value: string | undefined): number {
  if (value === undefined || value.trim() === "") return DEFAULT_KEEP_STORES;
  const parsed = Number(value);
  return Number.isInteger(parsed) && parsed >= 0 ? parsed : DEFAULT_KEEP_STORES;
}

/** Last-write time of a store directory, or 0 when it cannot be stat'ed. */
function modifiedMs(path: string): number {
  try {
    return statSync(path).mtimeMs;
  } catch {
    return 0;
  }
}

/** Optional overrides. Pi calls the default export with only the ExtensionAPI. */
export interface PiToolsSearchOptions {
  /** Where index stores live. Defaults to `<agent dir>/pi-tools-search`. */
  storeDir?: string;
  /**
   * Handed to `ZvecToolIndex.openOrBuild`, so a host can supply its own
   * embedding function and the model id that keys its cache, instead of the
   * model `EMBED_MODEL` selects.
   */
  index?: IndexBuildOptions;
  /**
   * Override the embedder selection — a host that runs its own embedding
   * service, or one that prefers a different model for a single session.
   * Defaults to `selectBackend()`, which reads `PI_TOOLS_SEARCH_EMBEDDER` and the
   * `BAILIAN_*` variables.
   */
  embedder?: EmbedderBackend;
  /**
   * What to rebuild with when the selected backend cannot embed at all — a
   * remote service that is down, a model that failed to load. Defaults to the
   * local model, so one bad endpoint costs a rebuild rather than the dense
   * channel.
   */
  fallbackEmbedder?: EmbedderBackend;
  /**
   * How many index stores to leave on disk, newest first; `0` disables pruning.
   * Defaults to `PI_TOOLS_SEARCH_KEEP` (5). Stores this session holds open are
   * never pruned, so a session that keeps flipping between tool sets can exceed
   * the limit until it ends.
   */
  keepStores?: number;
  /**
   * How many tools a `tool_search` call loads when the model omits `limit`.
   * Defaults to `PI_TOOLS_SEARCH_LIMIT` (8).
   */
  limit?: number;
  /**
   * Rank with BM25 alone and never build an index. Defaults to
   * `PI_TOOLS_SEARCH === "off"`.
   */
  forceBm25?: boolean;
  /**
   * Index the second dense view over each tool's property names. `false`
   * restores the v2 corpus exactly — same schema, same signature, same
   * 0.5/0.5 fusion — so an A/B on a real install changes one thing. Defaults
   * to `PI_TOOLS_SEARCH_NAME_VIEW !== "0"`.
   */
  nameView?: boolean;
}

export function piToolsSearch(pi: ExtensionAPI, options: PiToolsSearchOptions = {}) {
  // The environment is read here, not at import: the extension is installed
  // into a long-lived host, and a variable that changes between sessions must
  // take effect for the session that sees it.
  const limit = options.limit ?? parseLimit(process.env.PI_TOOLS_SEARCH_LIMIT);
  const forceBm25 = options.forceBm25 ?? isBm25Only(process.env.PI_TOOLS_SEARCH);
  const nameView = options.nameView ?? process.env.PI_TOOLS_SEARCH_NAME_VIEW !== "0";

  /**
   * The searchable corpus, rebuilt only when the registry actually changes.
   *
   * Pi hands back a fresh object graph on every `getAllTools()`, so the memo
   * compares content rather than identity; see `createCorpusMemo`. This is the
   * difference between a pointer test and rebuilding every document text per
   * query, which is where a long session's memory plateaus.
   */
  const corpus = createCorpusMemo(nameView);

  // One store per corpus signature: a changed tool set gets a fresh directory
  // instead of forcing a close/delete cycle on a live native collection.
  const storeDir =
    options.storeDir ?? process.env.PI_TOOLS_SEARCH_DIR ?? join(getAgentDir(), "pi-tools-search");

  let indexPromise: Promise<ZvecToolIndex> | null = null;
  let indexSignature = "";
  /**
   * Every store this session has opened or is still building, keyed by
   * signature.
   *
   * Holding them is what makes a corpus that flips back — an MCP server that
   * reconnects with the same tools — reuse the live collection. Without that, a
   * flip back either opens the same directory twice or, on a stale meta file,
   * deletes it while a native handle still points at it. Closed at shutdown,
   * never mid-query.
   */
  const live = new Map<string, Promise<ZvecToolIndex>>();

  // Old signatures are kept rather than overwritten, so switching a model or a
  // tool set back and forth does not cost a rebuild. The newest `keepStores` of
  // them survive; the rest are swept on every corpus change (see `pruneStores`).
  const keepStores = options.keepStores ?? parseKeepStores(process.env.PI_TOOLS_SEARCH_KEEP);

  // A key that has to survive a restart needs a home: Pi hands an extension no
  // settings map and no secret store, so this one sits beside the index.
  // Environment variables still win, and a malformed file is a warning.
  const config = loadConfig(getAgentDir());
  for (const problem of config.problems) console.warn(`[pi-tools-search] ${problem}`);

  // Read once per install: the backend decides the model, the query instruction
  // and the default weights, and all three are baked into the store.
  const backend =
    options.embedder ??
    selectBackend(mergeEnv(process.env, config.values), (message) =>
      console.warn(`[pi-tools-search] ${message}`),
    );
  if (backend.warning) console.warn(`[pi-tools-search] ${backend.warning}`);
  const modelId = options.index?.modelId ?? backend.modelId;
  /** Which source supplied the key, for `/pi-tools-status`; never the value. */
  const apiKeyFrom = backend.name === "bailian" ? keySource(process.env, config) : null;

  /** Explicit `options.index` wins; the backend fills whatever it left out. */
  function buildOptions(target: EmbedderBackend): IndexBuildOptions {
    return {
      ...options.index,
      embedFn: options.index?.embedFn ?? target.embedFn,
      modelId: options.index?.modelId ?? target.modelId,
      queryPrefix: options.index?.queryPrefix ?? target.queryPrefix,
      docPrefix: options.index?.docPrefix ?? target.docPrefix,
      // A host-supplied embedder has its own signal balance; do not lend it the
      // weights fitted for a heavier one.
      weights: options.index?.weights ?? (options.index?.embedFn ? undefined : target.weights),
    };
  }

  function openAt(
    target: EmbedderBackend,
    documents: readonly ToolDocument[],
  ): Promise<ZvecToolIndex> {
    return openSignature(storeSignature(documents, buildOptions(target)), target, documents);
  }

  /**
   * The one place a store directory is opened, so a signature is opened at most
   * once per session. A second open of the same path would either duplicate the
   * native handle or, when the meta file disagrees, rebuild over a directory the
   * first handle still owns.
   */
  function openSignature(
    signature: string,
    target: EmbedderBackend,
    documents: readonly ToolDocument[],
  ): Promise<ZvecToolIndex> {
    const existing = live.get(signature);
    if (existing) return existing;
    const pending = ZvecToolIndex.openOrBuild(
      documents,
      join(storeDir, `index-${signature}`),
      join(storeDir, `index-${signature}.meta.json`),
      buildOptions(target),
    );
    live.set(signature, pending);
    return pending;
  }

  /** `rmSync` that logs instead of throwing: a sweep must not fail a search. */
  function removeQuietly(path: string): boolean {
    try {
      rmSync(path, { recursive: true, force: true });
      return true;
    } catch (error) {
      console.warn(
        `[pi-tools-search] could not prune ${path}: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
      return false;
    }
  }

  /**
   * Delete all but the newest `keepStores` stores, on every corpus change.
   *
   * Three things are never deleted: the store this session answers from, every
   * other store it has open (a flip back has to find its directory again), and
   * anything touched in the last minute, which another process may be inserting
   * into right now. That grace window is the only guard across processes — there
   * is no lease — so a session that booted an hour ago can still lose a store
   * that falls outside the window when a newer session sweeps.
   */
  function pruneStores(): number {
    if (keepStores <= 0) return 0;
    let names: string[];
    try {
      names = readdirSync(storeDir);
    } catch {
      return 0;
    }
    const stores = names
      .filter((name) => STORE_DIR.test(name))
      .map((name) => {
        const path = join(storeDir, name);
        return { signature: name.slice("index-".length), path, mtime: modifiedMs(path) };
      })
      .sort((left, right) => right.mtime - left.mtime);
    const present = new Set(stores.map((store) => store.signature));
    let removed = 0;
    stores.forEach((store, rank) => {
      if (rank < keepStores || live.has(store.signature)) return;
      if (Date.now() - store.mtime < PRUNE_GRACE_MS) return;
      if (removeQuietly(store.path)) {
        removeQuietly(`${store.path}.meta.json`);
        removed++;
      }
    });
    // The sweep above lists directories, so a sidecar whose build never produced
    // one — interrupted between the two writes — would otherwise sit there
    // forever. Same grace window: a build still writing its meta keeps it.
    for (const name of names) {
      if (!META_FILE.test(name)) continue;
      const signature = name.slice("index-".length, -".meta.json".length);
      if (present.has(signature) || live.has(signature)) continue;
      const path = join(storeDir, name);
      if (Date.now() - modifiedMs(path) < PRUNE_GRACE_MS) continue;
      if (removeQuietly(path)) removed++;
    }
    return removed;
  }

  let signedCorpus: readonly ToolDocument[] | null = null;
  let signedSignature = "";

  /**
   * `storeSignature` walks every document's text, so it costs the same order of
   * work as building the corpus and gets the same treatment: one memo slot,
   * keyed on the array `corpus` hands back. Sound because the other half of the
   * key is frozen at install — `backend` and `options.index` are read once and
   * never reassigned, so `buildOptions(backend)` cannot change under a reused
   * corpus. The remote-to-local fallback signs against a different backend and
   * goes through `openAt` instead.
   */
  function signatureOf(documents: readonly ToolDocument[]): string {
    if (documents === signedCorpus) return signedSignature;
    signedCorpus = documents;
    signedSignature = storeSignature(documents, buildOptions(backend));
    return signedSignature;
  }

  /** Rebuild only when the corpus of searchable tools changes (MCP servers connect late). */
  function ensureIndex(documents: readonly ToolDocument[]): Promise<ZvecToolIndex> {
    const signature = signatureOf(documents);
    if (indexPromise && signature === indexSignature) return indexPromise;
    indexSignature = signature;
    const remote = backend.name === "bailian" && !options.index?.embedFn;
    const pending = openSignature(signature, backend, documents).then(async (index) => {
      // A remote embedder that never answers must not leave the session without
      // a dense channel: rebuild once against the local model, under its own
      // signature, and keep answering. The BM25-only store stays live.
      if (!remote || index.fallbackReason !== "embed") return index;
      const local =
        options.fallbackEmbedder ??
        localBackend(undefined, {
          warn: (message) => console.warn(`[pi-tools-search] ${message}`),
        });
      console.warn(
        `[pi-tools-search] remote embedder unavailable; rebuilt with the local model (${local.modelId})`,
      );
      return openAt(local, documents);
    });
    // Replaces the raw build registered by `openSignature`: a later flip back to
    // this signature must get the store the session is actually answering from.
    live.set(signature, pending);
    indexPromise = pending;
    // Off the query path: the index is usable now, and a sweep that fails must
    // not fail the search that triggered it. Safe to repeat — every store this
    // session has open is off limits.
    const sweep = (): void => {
      const removed = pruneStores();
      if (removed > 0) {
        console.warn(
          `[pi-tools-search] pruned ${removed} old index store${removed === 1 ? "" : "s"}`,
        );
      }
    };
    pending.then(sweep, sweep);
    return pending;
  }

  function rank(
    query: string,
    documents: readonly ToolDocument[],
    topk: number,
  ): Promise<{ matches: RankMatch[]; backend: string }> {
    if (forceBm25) {
      return Promise.resolve({ matches: bm25Rank(query, documents, topk), backend: "bm25" });
    }
    return ensureIndex(documents).then(async (index) => ({
      matches: await index.search(query, topk),
      backend: index.isFallback ? "bm25-fallback" : "zvec-hybrid",
    }));
  }

  // Activate the tool as soon as there is anything to search. Pi's built-in
  // tool_search stays inactive unless a deferred MCP server shows up; an
  // installed extension should not sit idle for the same reason.
  pi.on("session_start", () => {
    const active = pi.getActiveTools();
    if (active.includes(TOOL_SEARCH_NAME)) return;
    if (!pi.getAllTools().some((tool) => isSearchable(tool.exposure))) return;
    pi.setActiveTools([...active, TOOL_SEARCH_NAME]);
  });

  pi.on("session_shutdown", async () => {
    // One signature can hold two entries after a remote→local fallback (the
    // composed promise and the local one); `close()` tolerates the repeat.
    const closing = [...live.values()];
    indexPromise = null;
    indexSignature = "";
    live.clear();
    signedCorpus = null;
    signedSignature = "";
    for (const pending of closing) {
      const index = await pending.catch(() => null);
      index?.close();
    }
  });

  pi.registerTool({
    name: TOOL_SEARCH_NAME,
    label: TOOL_SEARCH_NAME,
    description:
      "# Tool discovery\n\nSearches over deferred tool metadata with hybrid semantic + lexical retrieval and exposes matching tools for the next model call.\n\nSome of the tools, such as tools of MCP servers, may not have been provided to you upfront, and you should use this tool (`tool_search`) to search for the required tools. For MCP tool discovery, always use `tool_search`.\n\nPass the user's request through as written: the index matches tool names, descriptions and parameter names, so the user's own nouns are what make a tool findable. Do not compress the request into a topic label or a keyword list.",
    promptSnippet: "Search for tools that are not loaded yet and load the matches",
    parameters: Type.Object({
      query: Type.String({
        description:
          "The user's request in their own words — copy the wording of the request you are satisfying, including any file names, units, identifiers or formats it names. Paraphrasing, summarizing into a task label, or reducing it to keywords loses the terms the index matches on.",
      }),
      limit: Type.Optional(
        Type.Number({ description: `Maximum number of tools to load (default ${limit})` }),
      ),
    }),
    // The contract Pi's MCP extension looks for when it activates tool_search:
    // model-only keeps it out of reach of codemode scripts, and reachesTools
    // tells the MCP layer to finish connecting servers before the call runs.
    exposure: "model-only",
    reachesTools: () => "all",
    defaultActive: false,

    async execute(_toolCallId, params) {
      const started = Date.now();
      const typed = typeof params.query === "string" ? params.query.trim() : "";
      if (typed === "") throw new Error("query must not be empty");
      const requested = params.limit;
      const max =
        typeof requested === "number" && Number.isInteger(requested) && requested > 0
          ? requested
          : limit;

      const activeSet = new Set(pi.getActiveTools());
      const { searchable, documents } = corpus(pi.getAllTools());
      if (searchable.length === 0) {
        return {
          content: [{ type: "text" as const, text: "No matching tools found." }],
          details: {
            loaded: [] as string[],
            backend: "none",
            ms: Date.now() - started,
          },
        };
      }

      // `activeSet` only sizes the candidate pool; the set is re-read below,
      // after the await, because a parallel tool_search may have loaded tools in
      // between and a write from this stale snapshot would drop them.
      const { matches, backend } = await rank(typed, documents, overFetch(max, activeSet.size));
      const current = pi.getActiveTools();
      const currentSet = new Set(current);
      const names = matches
        .filter((match) => !currentSet.has(match.name))
        .map((match) => match.name)
        .slice(0, max);

      if (names.length > 0) pi.setActiveTools([...current, ...names]);

      const descriptions = new Map<string, string>(
        searchable.map((tool): [string, string] => [tool.name, tool.description ?? ""]),
      );
      const text =
        names.length === 0
          ? "No matching tools found."
          : `Loaded ${names.length} tool${names.length === 1 ? "" : "s"}. They are available from your next call:\n${names
              .map((name) => `- ${name}: ${firstLine(descriptions.get(name) ?? "")}`)
              .join("\n")}`;

      return {
        content: [{ type: "text" as const, text }],
        details: { loaded: names, backend, ms: Date.now() - started },
      };
    },
  });

  pi.registerCommand("pi-tools-status", {
    description: "Show the pi-tools-search index state",
    handler: async (_args, ctx) => {
      const all = pi.getAllTools();
      const searchable = all.filter((tool) => isSearchable(tool.exposure));
      const active = new Set(pi.getActiveTools());
      if (forceBm25) {
        ctx.ui.notify(
          `pi-tools-search: BM25 mode (dense channel off)\n${searchable.length} searchable, ${searchable.filter((t) => !active.has(t.name)).length} not loaded`,
          "info",
        );
        return;
      }
      const embedder = `Embedder: ${modelId}${
        backend.name === "bailian" ? " (remote, BAILIAN)" : " (local)"
      }`;
      const keyLine = apiKeyFrom ? `Key: ${apiKeyFrom}` : null;
      const note = backend.warning ? [`Warning: ${backend.warning}`] : [];
      if (!indexPromise) {
        ctx.ui.notify(
          [
            `pi-tools-search: index not built yet`,
            embedder,
            ...(keyLine ? [keyLine] : []),
            ...note,
            `${searchable.length} searchable, ${searchable.filter((t) => !active.has(t.name)).length} not loaded`,
            "Ask the model to call tool_search, or run a query first.",
          ].join("\n"),
          "info",
        );
        return;
      }
      const index = await indexPromise;
      const { dense, name, lexical } = index.weights;
      const fusion = index.hasNameField
        ? `d${dense}/n${name}/s${lexical}`
        : `d${dense}/s${lexical}`;
      const remote = backend.remote;
      const usage = remote
        ? `Remote: ${remote.usage.requests} requests, ${remote.usage.tokens} tokens, ${remote.usage.retries} retries, ${remote.usage.failures} failures`
        : null;
      // What the store was actually built with, which is not the same thing as
      // what was asked for when the remote build failed and we rebuilt locally.
      const embedderLine = `Embedder: ${index.modelId}${
        backend.name === "bailian" && index.modelId === backend.modelId
          ? " (remote, BAILIAN)"
          : " (local)"
      }`;
      ctx.ui.notify(
        [
          `pi-tools-search: ${index.isFallback ? `BM25 fallback (${index.fallbackReason ?? "zvec"} unavailable)` : `zvec hybrid ${fusion}`}`,
          embedderLine,
          ...(keyLine ? [keyLine] : []),
          ...note,
          ...(usage ? [usage] : []),
          `Indexed ${index.documents.length} tools · ${index.origin} in ${index.buildMs}ms`,
          `${searchable.filter((tool) => !active.has(tool.name)).length} of ${searchable.length} searchable tools not loaded`,
          `Store: ${join(storeDir, `index-${indexSignature}`)}`,
        ].join("\n"),
        "info",
      );
    },
  });
}

/** Pi loads an extension's default export with just the ExtensionAPI. */
export default piToolsSearch;
