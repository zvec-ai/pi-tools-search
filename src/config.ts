/**
 * The optional per-install config file: `<agent dir>/pi-tools-search/config.json`.
 *
 * Pi hands an extension nothing but the `ExtensionAPI` — `settings.json` has no
 * per-extension map and no secret store — so a key that should survive a
 * restart has only two homes: an environment variable the user keeps exporting,
 * or a file the extension reads itself. This module is the second one.
 *
 * The environment still wins. A one-off `BAILIAN_API_KEY=… pi` must not require
 * editing the file, and an empty variable counts as unset, so `BAILIAN_API_KEY=
 * pi` cannot silently shadow a key that is already on disk.
 *
 * Nothing here imports Pi: the path is passed in, so the file stays testable
 * without the agent package.
 */
import { readFileSync, statSync } from "node:fs";
import { join } from "node:path";

export const CONFIG_FILE = "config.json";

/** What the file may contain. Every field maps to one environment variable. */
export interface RemoteConfig {
  /** `bailian` turns the remote backend on; `local` keeps the shipped default. */
  embedder?: string;
  /** The API key itself — the one value worth `chmod 600`. */
  apiKey?: string;
  /** Remote model id; `BAILIAN_EMBED_MODEL`. */
  model?: string;
  /** Vector width; `BAILIAN_EMBED_DIM`. Changing it rebuilds the store. */
  dim?: number;
  /** OpenAI-compatible endpoint override; `BAILIAN_EMBED_URL`. */
  url?: string;
  /** Per-request timeout in ms; `BAILIAN_EMBED_TIMEOUT_MS`. */
  timeoutMs?: number;
}

export interface LoadedConfig {
  /** The file the values came from, or `null` when there is none. */
  path: string | null;
  values: RemoteConfig;
  /** One line each for the log; a bad file is reported, never fatal. */
  problems: string[];
}

/** Where the file lives for a given agent directory. */
export function configPath(agentDir: string): string {
  return join(agentDir, "pi-tools-search", CONFIG_FILE);
}

/**
 * Read the file if it exists.
 *
 * Deliberately forgiving, like `selectBackend`: a missing file is the normal
 * case and is not a problem, and a malformed one keeps the extension running on
 * the environment and the defaults rather than refusing to start.
 */
export function loadConfig(agentDir: string): LoadedConfig {
  const path = configPath(agentDir);
  let raw: string;
  try {
    raw = readFileSync(path, "utf8");
  } catch {
    return { path: null, values: {}, problems: [] };
  }

  const problems = permissionProblems(path);
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    problems.push(`${path} is not valid JSON; ignoring it`);
    return { path, values: {}, problems };
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    problems.push(`${path} must hold a JSON object; ignoring it`);
    return { path, values: {}, problems };
  }

  const values: RemoteConfig = {};
  const record = parsed as Record<string, unknown>;
  const text = (key: keyof RemoteConfig): void => {
    const value = record[key];
    if (value === undefined) return;
    if (typeof value === "string" && value.trim() !== "") {
      values[key] = value.trim() as never;
      return;
    }
    problems.push(`${path}: "${key}" must be a non-empty string; ignored`);
  };
  const size = (key: "dim" | "timeoutMs"): void => {
    const value = record[key];
    if (value === undefined) return;
    if (typeof value === "number" && Number.isInteger(value) && value > 0) {
      values[key] = value;
      return;
    }
    problems.push(`${path}: "${key}" must be a positive integer; ignored`);
  };

  text("embedder");
  text("apiKey");
  text("model");
  text("url");
  size("dim");
  size("timeoutMs");
  return { path, values, problems };
}

/** The file as an environment-shaped object, ready for `selectBackend`. */
export function configEnv(values: RemoteConfig): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {};
  if (values.embedder !== undefined) env.PI_TOOLS_SEARCH_EMBEDDER = values.embedder;
  if (values.apiKey !== undefined) env.BAILIAN_API_KEY = values.apiKey;
  if (values.model !== undefined) env.BAILIAN_EMBED_MODEL = values.model;
  if (values.dim !== undefined) env.BAILIAN_EMBED_DIM = String(values.dim);
  if (values.url !== undefined) env.BAILIAN_EMBED_URL = values.url;
  if (values.timeoutMs !== undefined) env.BAILIAN_EMBED_TIMEOUT_MS = String(values.timeoutMs);
  return env;
}

/**
 * File first, environment second, blanks skipped.
 *
 * The skip matters: shells and CI runners export empty strings all the time,
 * and treating `BAILIAN_API_KEY=""` as "set" would silently disable the remote
 * backend on a machine that has a perfectly good key in the file.
 */
export function mergeEnv(base: NodeJS.ProcessEnv, values: RemoteConfig): NodeJS.ProcessEnv {
  const merged = configEnv(values);
  for (const [key, value] of Object.entries(base)) {
    if (value !== undefined && value.trim() !== "") merged[key] = value;
  }
  return merged;
}

/** Where the key in use came from, for `/pi-tools-status`; never the value itself. */
export function keySource(env: NodeJS.ProcessEnv, loaded: LoadedConfig): string | null {
  if (env.BAILIAN_API_KEY?.trim()) return "BAILIAN_API_KEY";
  return loaded.values.apiKey === undefined ? null : (loaded.path ?? CONFIG_FILE);
}

/**
 * A group- or world-readable key file is one `cat` away from a leak.
 *
 * POSIX only: Windows has no mode to read. `statSync().mode` is a constant
 * there and always reports group/world bits, while the real access control is
 * an ACL Node cannot inspect — a warning that no `chmod` can clear is worse
 * than no warning.
 */
function permissionProblems(path: string): string[] {
  if (process.platform === "win32") return [];
  try {
    const mode = statSync(path).mode & 0o777;
    if ((mode & 0o077) === 0) return [];
    return [`${path} is readable by other users (mode ${mode.toString(8)}); run chmod 600 on it`];
  } catch {
    return [];
  }
}
