/**
 * Decide whether the packed candidate still has to reach npm, or whether this
 * exact artifact is already there.
 *
 * npm versions are immutable, so a release that failed midway (say the registry
 * smoke on Windows) must be retryable: re-running has to reuse the bytes that
 * are already published instead of republishing or bumping the version. `npm
 * pack` sets fixed mtimes, so packing the same tree twice yields byte-identical
 * tarballs; comparing that tarball's integrity with the registry's
 * `dist.integrity` separates "already published, same artifact" from "version
 * squatted by different bytes", and only the second one is a hard error.
 *
 * Env:
 *   RELEASE_TARBALL_DIR  directory holding exactly one `.tgz` (required)
 *   NPM_REGISTRY_URL     registry base URL (default https://registry.npmjs.org)
 *   GITHUB_OUTPUT        when set, emits `name`, `version` and `decision`
 */
import { createHash } from "node:crypto";
import { appendFileSync, readFileSync, readdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(fileURLToPath(new URL(".", import.meta.url)), "..");
const REGISTRY = (process.env.NPM_REGISTRY_URL ?? "https://registry.npmjs.org").replace(/\/+$/, "");

interface Manifest {
  name: string;
  version: string;
}

interface RegistryVersion {
  dist?: { integrity?: string; shasum?: string };
}

function singleTarball(dir: string): string {
  const tarballs = readdirSync(dir)
    .filter((name) => name.endsWith(".tgz"))
    .sort();
  if (tarballs.length !== 1) {
    throw new Error(`expected exactly one .tgz in ${dir}, found ${tarballs.length}`);
  }
  return join(dir, tarballs[0]);
}

/** npm publishes SRI `sha512-` digests; the same encoding keeps comparisons honest. */
function integrityOf(file: string): string {
  return `sha512-${createHash("sha512").update(readFileSync(file)).digest("base64")}`;
}

async function publishedVersion(name: string, version: string): Promise<RegistryVersion | null> {
  const url = `${REGISTRY}/${encodeURIComponent(name)}`;
  const response = await fetch(url, { headers: { accept: "application/json" } });
  // A missing package and a missing version are the same decision: publish.
  if (response.status === 404) return null;
  if (!response.ok) {
    throw new Error(`registry lookup failed: ${response.status} ${response.statusText} (${url})`);
  }
  const metadata = (await response.json()) as { versions?: Record<string, RegistryVersion> };
  return metadata.versions?.[version] ?? null;
}

const directory = process.env.RELEASE_TARBALL_DIR?.trim();
if (!directory) {
  throw new Error("RELEASE_TARBALL_DIR must point at the directory holding the packed tarball");
}

const manifest = JSON.parse(readFileSync(join(ROOT, "package.json"), "utf8")) as Manifest;
const tarball = singleTarball(resolve(directory));
const local = integrityOf(tarball);
const published = await publishedVersion(manifest.name, manifest.version);

let decision: "published" | "unpublished";
if (!published) {
  decision = "unpublished";
  console.log(`${manifest.name}@${manifest.version} is not on ${REGISTRY}; publishing ${tarball}`);
} else {
  if (!published.dist?.integrity) {
    throw new Error(
      `${manifest.name}@${manifest.version} is published without a dist.integrity; refusing to guess`,
    );
  }
  if (published.dist.integrity !== local) {
    throw new Error(
      `${manifest.name}@${manifest.version} is already published with different bytes\n` +
        `  registry: ${published.dist.integrity}\n  local:    ${local}\n` +
        "npm versions are immutable — bump the version instead of republishing",
    );
  }
  decision = "published";
  console.log(
    `${manifest.name}@${manifest.version} is already published with identical bytes; reusing it`,
  );
}

if (process.env.GITHUB_OUTPUT) {
  appendFileSync(
    process.env.GITHUB_OUTPUT,
    `name=${manifest.name}\nversion=${manifest.version}\ndecision=${decision}\n`,
  );
}
