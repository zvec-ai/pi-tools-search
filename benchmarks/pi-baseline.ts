/**
 * Locates Pi's built-in `tool_search` implementation, so the benchmarks measure
 * the real baseline (Pi's `Bm25Ranker` and `createToolSearchDocument`) rather
 * than a re-typed copy that could drift.
 *
 * Resolution order:
 *   1. `PI_TOOL_JS` — path to `dist/extensions/tool-search/tool.js` itself;
 *   2. `PI_DIST`    — root of a Pi installation;
 *   3. whatever `@earendil-works/pi-coding-agent` this repository resolves.
 *
 * Pi is a dev dependency here, so (3) works after `npm ci`. Set `PI_DIST` when
 * you want the baseline taken from a different Pi build than the one installed.
 */
import { existsSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const TOOL_JS_RELATIVE = join("dist", "extensions", "tool-search", "tool.js");
const PACKAGE = "@earendil-works/pi-coding-agent";
const HERE = dirname(fileURLToPath(import.meta.url));

function resolvePackageRoot(): string | null {
  // The package entry point is `<root>/dist/index.js`.
  try {
    const entry = createRequire(import.meta.url).resolve("@earendil-works/pi-coding-agent");
    return dirname(dirname(fileURLToPath(entry)));
  } catch {
    // Pi ships ESM-only (`exports` has an `import` condition but no `require`
    // one), so `require.resolve` throws ERR_PACKAGE_PATH_NOT_EXPORTED even when
    // the package is installed, and `import.meta.resolve` is not available under
    // every loader. Walk the tree instead: without this the benchmarks silently
    // measured the local port while Pi sat in `node_modules`.
    let directory = HERE;
    for (;;) {
      const candidate = join(directory, "node_modules", PACKAGE, "package.json");
      if (existsSync(candidate)) return dirname(candidate);
      const parent = dirname(directory);
      if (parent === directory) return null;
      directory = parent;
    }
  }
}

/** Candidate path, or null when no Pi installation can be found. May not exist. */
export function piToolSearchPath(): string | null {
  if (process.env.PI_TOOL_JS) return process.env.PI_TOOL_JS;
  const root = process.env.PI_DIST ?? resolvePackageRoot();
  return root === null ? null : join(root, TOOL_JS_RELATIVE);
}

/** Path to an existing Pi baseline module, or a message explaining why there is none. */
export function piToolSearchOrReason(): { path: string } | { reason: string } {
  const path = piToolSearchPath();
  if (path === null) {
    return {
      reason: "no @earendil-works/pi-coding-agent installation resolved; set PI_DIST or PI_TOOL_JS",
    };
  }
  if (!existsSync(path)) return { reason: `not found: ${path}` };
  return { path };
}

/** Like `piToolSearchOrReason`, but throws: for benchmarks that cannot run without Pi. */
export function requirePiToolSearch(): string {
  const found = piToolSearchOrReason();
  if ("reason" in found) {
    throw new Error(
      `This benchmark needs Pi's built-in tool_search as its baseline, but ${found.reason}.`,
    );
  }
  return found.path;
}
