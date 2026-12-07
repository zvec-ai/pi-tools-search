/**
 * Package-consumer smoke: prove the *published artifact* installs and runs in the
 * topology Pi actually uses, then exits cleanly.
 *
 * Why this exists: npm ignores a dependency's `overrides`, and Pi installs this
 * package as a dependency of its own `pi-extensions` root (see Pi's
 * `core/package-manager.js` → `ensureNpmProject`). So a version pin that lives
 * only in our root `overrides` never reaches a real install — the exact gap that
 * let a buggy transitive `onnxruntime-node` (1.21.0, pinned by transformers 3.8.x)
 * slip through and abort with `mutex lock failed` on `process.exit` on macOS.
 *
 * This script installs the artifact under test into a throwaway consumer with
 * `--omit=dev --omit=peer` (how Pi installs it), runs the real embedding model,
 * and ends the child with `process.exit(0)` *without* closing the index — the
 * worst case for the native teardown path. A good runtime exits 0; a bad one
 * aborts (SIGABRT), which fails the smoke. The repo-level `npm run smoke` cannot
 * catch this because it runs against the root install, where `overrides` apply.
 *
 * Opt-in: downloads real model weights (~57 MB for the default bekko table,
 * ~470 MB with `EMBED_MODEL=minilm`) into `PI_TOOLS_SEARCH_MODEL_CACHE`; `npm test` does
 * not run it.
 *
 * Tarball source: `PI_TOOLS_SEARCH_PACKAGE_TARBALL` — a `.tgz` file or a
 * directory holding exactly one (publish.yml points this at the release
 * candidate). When unset, the working tree is packed here (smoke.yml).
 *
 * Registry source: `PI_TOOLS_SEARCH_REGISTRY_SPEC` (`name@version`) installs
 * the published artifact instead of a local tarball, which is how publish.yml
 * proves the release after it lands on npm rather than before.
 * `NPM_REGISTRY_URL` overrides where the availability poll looks
 * (default `https://registry.npmjs.org`), matching `release-preflight.ts`.
 */
import { spawnSync } from "node:child_process";
import {
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(fileURLToPath(new URL(".", import.meta.url)), "..");
const INSTALL_TIMEOUT_MS = 600_000;

/**
 * Releases are installed back from the registry after publication.
 *
 * npm acknowledges a `publish` before the version is queryable: it opens the
 * package through a server-side staged-publish placeholder, lands the real
 * version later (76s for the 0.1.0 bootstrap), and CDN edges keep replaying the
 * earlier 404 for a while after that. So poll the packument until the version is
 * actually served, then install. Waiting first also keeps the two failure modes
 * apart — a slow registry says so by name instead of surfacing as a broken
 * artifact.
 */
const REGISTRY_SPEC = process.env.PI_TOOLS_SEARCH_REGISTRY_SPEC?.trim();
const REGISTRY = (process.env.NPM_REGISTRY_URL ?? "https://registry.npmjs.org").replace(/\/+$/, "");
const REGISTRY_WAIT_MS = 600_000;
const REGISTRY_POLL_MS = 10_000;
/** Transient install failures only; the availability wait above absorbs the lag. */
const REGISTRY_INSTALL_ATTEMPTS = 3;
const REGISTRY_RETRY_MS = 15_000;

/** Synchronous sleep keeps the install flow linear; nothing else runs in this process. */
function sleepSync(ms: number): void {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
}

/**
 * Runs in the consumer against the installed package. Imports the retrieval
 * engine directly (it needs only `@zvec/zvec` and the tokenizer, not the Pi
 * peers or the optional transformer stack), builds with the REAL embedder,
 * checks English queries, writes a result file (stdout is not reliably flushed
 * across `process.exit`), then exits with a live native collection to exercise
 * the teardown path.
 */
const CONSUMER_SCRIPT = `
import { ZvecToolIndex } from "@zvec/pi-tools-search/src/zvec-index.ts";
import { defaultSpec } from "@zvec/pi-tools-search/src/embedder.ts";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const resultFile = process.env.ZVEC_SMOKE_RESULT_FILE;
const docs = [
  { id: "send_email", text: "send_email Send an email message to a recipient with subject and body" },
  { id: "get_weather", text: "get_weather Get the current weather and forecast for a city" },
  { id: "create_issue", text: "create_issue Open a GitHub issue with title body and labels" },
];
const dir = mkdtempSync(join(tmpdir(), "zts-consumer-smoke-"));
const index = await ZvecToolIndex.openOrBuild(docs, join(dir, "index"), join(dir, "index.meta.json"));
const checks = [
  ["weather forecast for a city", "get_weather"],
  ["open a github issue with a title and body", "create_issue"],
];
// The shipped default (bekko) is multilingual; the probe only skips under
// EMBED_MODEL=potion, whose vocabulary has no Chinese.
if (defaultSpec().id !== "minishlab/potion-code-16M-v2") {
  checks.push(["帮我给老板发一封邮件", "send_email"]);
}
const results = [];
for (const [query, expected] of checks) {
  const hits = await index.search(query, 3);
  results.push({ query, expected, top: hits[0] ? hits[0].name : null });
}
const ok = !index.isFallback && results.every((r) => r.top === r.expected);
if (resultFile) writeFileSync(resultFile, JSON.stringify({ ok, isFallback: index.isFallback, results }));
console.log("consumer-smoke ok=" + ok + " " + JSON.stringify(results));
// Deliberately do NOT close the index: exit with a live native collection and a
// live onnxruntime session. A buggy onnxruntime-node aborts here (SIGABRT).
process.exit(ok ? 0 : 1);
`;

/** Recursive size in bytes; `du` is not available everywhere npm runs. */
const TOOLING = new Set(["tsx", "esbuild", "@esbuild"]);
function sizeOf(path: string, skipTooling = false): number {
  const stats = lstatSync(path);
  if (!stats.isDirectory()) return stats.size;
  return readdirSync(path).reduce((sum, name) => {
    if (skipTooling && TOOLING.has(name)) return sum;
    return sum + sizeOf(join(path, name), skipTooling);
  }, 0);
}

/** Runs npm the way Pi's own installer does; prefers the running npm-cli.js. */
function npm(args: string[], cwd: string): void {
  const npmExecPath = process.env.npm_execpath;
  const command = npmExecPath ? process.execPath : process.platform === "win32" ? "npm.cmd" : "npm";
  const argv = npmExecPath ? [npmExecPath, ...args] : args;
  const result = spawnSync(command, argv, {
    cwd,
    stdio: "inherit",
    timeout: INSTALL_TIMEOUT_MS,
  });
  if (result.status !== 0) {
    throw new Error(`npm ${args.join(" ")} failed (exit ${result.status ?? result.signal})`);
  }
}

function findSingleTarball(dir: string): string {
  const tarballs = readdirSync(dir)
    .filter((name) => name.endsWith(".tgz"))
    .sort();
  if (tarballs.length !== 1) {
    throw new Error(`expected exactly one .tgz in ${dir}, found ${tarballs.length}`);
  }
  return join(dir, tarballs[0]);
}

function resolveTarball(workDir: string): string {
  const configured = process.env.PI_TOOLS_SEARCH_PACKAGE_TARBALL?.trim();
  if (configured) {
    const candidate = resolve(configured);
    if (!existsSync(candidate)) {
      throw new Error(`PI_TOOLS_SEARCH_PACKAGE_TARBALL not found: ${candidate}`);
    }
    return statSync(candidate).isFile() ? candidate : findSingleTarball(candidate);
  }
  const packDir = join(workDir, "pack");
  mkdirSync(packDir, { recursive: true });
  npm(["pack", "--pack-destination", packDir], ROOT);
  return findSingleTarball(packDir);
}

/**
 * Blocks until the registry serves `name@version`. A `@next`-style tag has no
 * version to wait for and returns at once, like `verifyInstalledVersion` skips it.
 */
async function waitForRegistryVersion(spec: string): Promise<void> {
  const at = spec.lastIndexOf("@");
  const version = spec.slice(at + 1);
  if (!/^\d/.test(version)) return;
  const name = spec.slice(0, at);
  const url = `${REGISTRY}/${name.replace("/", "%2f")}`;
  const deadline = Date.now() + REGISTRY_WAIT_MS;
  for (let attempt = 1; ; attempt++) {
    const response = await fetch(url, { headers: { accept: "application/json" } });
    if (response.ok) {
      const packument = (await response.json()) as { versions?: Record<string, unknown> };
      if (packument.versions?.[version]) {
        console.log(`[smoke:package] registry serves ${name}@${version}`);
        return;
      }
    }
    if (Date.now() >= deadline) {
      throw new Error(
        `${name}@${version} is still not queryable at ${url} after ` +
          `${REGISTRY_WAIT_MS / 1000}s (last status ${response.status})`,
      );
    }
    console.warn(
      `[smoke:package] waiting for ${name}@${version} to reach the registry ` +
        `(attempt ${attempt}, status ${response.status})`,
    );
    sleepSync(REGISTRY_POLL_MS);
  }
}

/**
 * Install as a dependency, no dev, no peer — exactly Pi's npm topology, so our
 * root `overrides` do NOT apply and the real transitive tree is exercised.
 * `tsx` is added so the consumer can run the package's published `.ts` sources.
 */
function installConsumer(dir: string, spec: string, fromRegistry: boolean): void {
  const args = ["install", spec, "tsx", "--omit=dev", "--omit=peer", "--no-audit", "--no-fund"];
  // npm caches a metadata miss, so a fresh version needs a forced revalidation.
  if (fromRegistry) args.push("--prefer-online");
  const attempts = fromRegistry ? REGISTRY_INSTALL_ATTEMPTS : 1;
  for (let attempt = 1; ; attempt++) {
    try {
      npm(args, dir);
      return;
    } catch (error) {
      if (attempt === attempts) throw error;
      rmSync(join(dir, "node_modules"), { recursive: true, force: true });
      rmSync(join(dir, "package-lock.json"), { force: true });
      console.warn(
        `[smoke:package] install attempt ${attempt}/${attempts} failed; ` +
          `retrying in ${REGISTRY_RETRY_MS / 1000}s`,
      );
      sleepSync(REGISTRY_RETRY_MS);
    }
  }
}

/** A `@next`-style spec has no version to compare against; only pin exact versions. */
function verifyInstalledVersion(dir: string, spec: string): void {
  const requested = spec.slice(spec.lastIndexOf("@") + 1);
  if (!/^\d/.test(requested)) return;
  const name = spec.slice(0, spec.lastIndexOf("@"));
  const installed = JSON.parse(
    readFileSync(join(dir, "node_modules", ...name.split("/"), "package.json"), "utf8"),
  ) as { version?: string };
  if (installed.version !== requested) {
    throw new Error(`installed ${installed.version ?? "unknown"}, expected ${requested}`);
  }
  console.log(`[smoke:package] installed version: ${installed.version}`);
}

const workRoot = mkdtempSync(join(tmpdir(), "pi-tools-search-pkg-smoke-"));
try {
  const target = REGISTRY_SPEC
    ? { source: "registry", spec: REGISTRY_SPEC }
    : { source: "tarball", spec: resolveTarball(workRoot) };
  console.log(`[smoke:package] ${target.source}: ${target.spec}`);

  const consumerDir = join(workRoot, "consumer");
  mkdirSync(consumerDir, { recursive: true });
  writeFileSync(
    join(consumerDir, "package.json"),
    `${JSON.stringify({ private: true, type: "module" }, null, 2)}\n`,
  );

  if (target.source === "registry") await waitForRegistryVersion(target.spec);
  installConsumer(consumerDir, target.spec, target.source === "registry");
  if (target.source === "registry") verifyInstalledVersion(consumerDir, target.spec);

  const ortPackage = join(consumerDir, "node_modules", "onnxruntime-node", "package.json");
  if (existsSync(ortPackage)) {
    const ort = JSON.parse(readFileSync(ortPackage, "utf8")) as { version?: string };
    console.log(`[smoke:package] consumer onnxruntime-node: ${ort.version ?? "unknown"}`);
  } else {
    // The default (bekko) table needs the runtime; say so instead of implying a bug.
    console.log("[smoke:package] consumer onnxruntime-node: absent, cannot embed");
  }
  const nodeModules = join(consumerDir, "node_modules");
  const total = sizeOf(nodeModules);
  const runtime = sizeOf(nodeModules, true);
  console.log(
    `[smoke:package] consumer node_modules: ${(total / 1e6).toFixed(1)} MB ` +
      `(${((total - runtime) / 1e6).toFixed(1)} MB is the tsx/esbuild tooling this smoke installs)`,
  );
  console.log(`[smoke:package] extension + runtime deps: ${(runtime / 1e6).toFixed(1)} MB`);
  for (const name of ["@zvec", "@huggingface", "onnxruntime-node"]) {
    const sub = join(nodeModules, name);
    if (existsSync(sub)) {
      console.log(`[smoke:package] ${name}: ${(sizeOf(sub) / 1e6).toFixed(1)} MB`);
    }
  }

  const resultFile = join(workRoot, "result.json");
  const scriptPath = join(consumerDir, "consumer-smoke.mjs");
  writeFileSync(scriptPath, CONSUMER_SCRIPT);

  const child = spawnSync(process.execPath, ["--import", "tsx", scriptPath], {
    cwd: consumerDir,
    stdio: ["ignore", "pipe", "pipe"],
    encoding: "utf8",
    timeout: INSTALL_TIMEOUT_MS,
    env: { ...process.env, ZVEC_SMOKE_RESULT_FILE: resultFile },
  });
  if (child.stdout) process.stdout.write(child.stdout);
  if (child.stderr) process.stderr.write(child.stderr);

  if (child.signal) {
    throw new Error(
      `consumer smoke killed by signal ${child.signal} — native teardown crash on process.exit?`,
    );
  }
  if (child.status !== 0) {
    throw new Error(`consumer smoke exited with code ${child.status}`);
  }
  const parsed = existsSync(resultFile)
    ? (JSON.parse(readFileSync(resultFile, "utf8")) as { ok?: boolean })
    : {};
  if (parsed.ok !== true) {
    throw new Error(`consumer smoke did not pass: ${JSON.stringify(parsed)}`);
  }
  console.log(
    `[smoke:package] PASS — ${target.source === "registry" ? "registry artifact" : "packed tarball"} ` +
      "installed as a dependency, ran the real model, and exited 0 via process.exit",
  );
} finally {
  rmSync(workRoot, { recursive: true, force: true });
}
