/**
 * What enabling this extension costs a Pi session in resident memory.
 *
 * The honest baseline is a process that already holds Pi, not a bare one:
 * `src/index.ts` imports `getAgentDir` from `@earendil-works/pi-coding-agent` at
 * runtime, so measuring from an empty node process charges the extension for the
 * whole of Pi's module graph — about 160 MB that a real session has already paid
 * for. Both origins are printed, because "how much bigger is my Pi" and "how
 * much of that is the extension" are different questions.
 *
 * Run it once per model, in its own process: an ONNX session and a tokenizer
 * cannot be unloaded, so a second configuration in the same process would report
 * the first one's memory as its own floor.
 *
 *   node --expose-gc --import tsx benchmarks/run_memory.ts                 # bekko, cold build
 *   node --expose-gc --import tsx benchmarks/run_memory.ts --model potion
 *   node --expose-gc --import tsx benchmarks/run_memory.ts --model-only    # weights alone
 *   node --expose-gc --import tsx benchmarks/run_memory.ts --store /tmp/k  # keep the store
 *   node --expose-gc --import tsx benchmarks/run_memory.ts --store /tmp/k  # warm reopen
 *
 * `--expose-gc` is what makes the heap column meaningful: without an explicit
 * collection the reading is wherever the allocator happened to stop, not what
 * the session is holding. RSS sits alongside it because most of this footprint
 * is native — the ONNX runtime and the zvec collection live outside the V8 heap,
 * and `memoryUsage().external` does not account for a dlopen'd C++ allocator.
 */
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";

const ROOT = resolve(fileURLToPath(new URL(".", import.meta.url)), "..");
const MB = 1e6;

interface CorpusTool {
  name: string;
  description?: string;
  parameters?: unknown;
}
interface CorpusQuery {
  query: string;
}

function arg(name: string, fallback = ""): string {
  const at = process.argv.indexOf(`--${name}`);
  return at > 0 && process.argv[at + 1] ? process.argv[at + 1] : fallback;
}

const MODEL = arg("model", process.env.EMBED_MODEL ?? "");
const QUERY_COUNT = Number(arg("queries", "200"));
const MODEL_ONLY = process.argv.includes("--model-only");
const storeArg = arg("store") ? resolve(arg("store")) : "";
// Deliberately not cleared: pointing `--store` at a directory a previous run
// left behind is how the warm reopen is measured, and the extension decides
// between building and reopening from the corpus signature.
const warm = Boolean(storeArg) && existsSync(storeArg);
// Without `--store` the run gets a throwaway directory, so measuring memory
// never writes into the real `~/.pi/agent` store a live Pi session is using.
const storeDir = storeArg || mkdtempSync(join(tmpdir(), "pi-tools-search-mem-"));
// The extension reads the environment when it is installed, not when it searches.
if (MODEL) process.env.EMBED_MODEL = MODEL;

interface Reading {
  label: string;
  rss: number;
  heap: number;
  native: number;
}

const stages: Reading[] = [];
/**
 * The highest RSS seen while searching, sampled without a collection.
 *
 * `mark` forces a GC so its readings are comparable, but Pi never calls one, so
 * a session that searches a lot lets V8 grow the heap until it decides not to.
 * That high-water mark is pages the OS does not get back, and reporting only
 * the collected figure would understate what a long session looks like from
 * outside. Both numbers are printed for that reason.
 */
let peakRss = 0;

/**
 * One reading of the process, taken after a full collection so the heap column
 * says what is live rather than what has not been swept yet.
 */
function mark(label: string): Reading {
  if (typeof globalThis.gc === "function") {
    globalThis.gc();
    globalThis.gc();
  }
  const memory = process.memoryUsage();
  const reading: Reading = {
    label,
    rss: memory.rss,
    heap: memory.heapUsed,
    native: memory.external + memory.arrayBuffers,
  };
  const previous = stages.at(-1);
  stages.push(reading);
  const step = previous ? (reading.rss - previous.rss) / MB : 0;
  const stepText = previous ? `step ${step >= 0 ? "+" : ""}${step.toFixed(1).padStart(6)}` : "";
  console.log(
    `${label.padEnd(38)} rss ${(reading.rss / MB).toFixed(1).padStart(7)} MB` +
      `  ${stepText.padStart(13)}` +
      `   heap ${(reading.heap / MB).toFixed(1).padStart(6)}` +
      `   native ${(reading.native / MB).toFixed(1).padStart(6)}`,
  );
  return reading;
}

/** The cost of the extension against both origins, at the stage handed in. */
function report(end: Reading): void {
  const overPi = (end.rss - piBaseline.rss) / MB;
  const overNode = (end.rss - nodeBaseline.rss) / MB;
  console.log(
    `\n=> live, over the Pi host baseline: ${overPi.toFixed(1)} MB rss ` +
      `(${((end.heap - piBaseline.heap) / MB).toFixed(1)} MB heap)`,
  );
  console.log(
    `=> live, over a bare node process: ${overNode.toFixed(1)} MB rss ` +
      `— wrongly includes Pi's own ${((piBaseline.rss - nodeBaseline.rss) / MB).toFixed(0)} MB`,
  );
  if (peakRss > 0) {
    console.log(
      `=> peak rss while searching:  ${((peakRss - piBaseline.rss) / MB).toFixed(1)} MB over the ` +
        `Pi host baseline, before any collection (${((peakRss - end.rss) / MB).toFixed(1)} MB of ` +
        "that is reclaimable garbage)",
    );
  }
}

const nodeBaseline = mark("node + tsx loader");

// Dynamic imports from here on: the module graph is itself one of the things
// being measured, and a static import would fold it into the baseline.
await import("@earendil-works/pi-coding-agent");
const piBaseline = mark("Pi host loaded (the real baseline)");

if (MODEL_ONLY) {
  // Weights and runtime with no index, so the combined first-search step below
  // can be split into "the model" and "the collection".
  const { selectBackend } = await import("../src/backend.ts");
  // The environment, not `{}`: `--model` is how this branch is configured.
  const backend = selectBackend(process.env, (message) => console.log(`  warn: ${message}`));
  mark(`backend selected (${backend.modelId})`);
  const vectors = await backend.embedFn!(["send an email message to a recipient"]);
  mark(`model loaded, 1 text embedded (${vectors[0].length}-d)`);
  for (let i = 0; i < 1094; i++) await backend.embedFn!([`a tool description number ${i}`]);
  report(mark("model loaded, 1094 texts embedded"));
  process.exit(0);
}

const { createPiStub, toolInfo } = await import("../test/fixtures/pi-stub.ts");
const corpus = JSON.parse(
  readFileSync(join(ROOT, "benchmarks", "corpus.json"), "utf8"),
) as CorpusTool[];
const queries = JSON.parse(
  readFileSync(join(ROOT, "benchmarks", "queries.json"), "utf8"),
) as CorpusQuery[];

const install = (await import("../src/index.ts")).default;
mark("extension module graph loaded");

const pi = createPiStub({
  allTools: corpus.map((tool) =>
    toolInfo(tool.name, {
      description: tool.description,
      parameters: tool.parameters as never,
      exposure: "deferred",
    }),
  ),
  activeTools: ["tool_search"],
});
install(pi.api, { storeDir });
mark(`installed over ${corpus.length} deferred tools`);

await pi.callTool("tool_search", { query: queries[0].query });
mark(`first tool_search (model + ${warm ? "reopened" : "built"} index)`);

const planned = Math.min(QUERY_COUNT, queries.length);
for (let i = 1; i < planned; i++) {
  await pi.callTool("tool_search", { query: queries[i].query });
  peakRss = Math.max(peakRss, process.memoryUsage().rss);
}
// The stage the totals are reported from: the session as it actually sits
// between searches, before `session_shutdown` tears the collection down.
const steady = mark(`after ${planned} distinct queries`);

for (const line of await pi.runCommand("pi-tools-status", "")) {
  if (/Store|Embedder|Indexed|loaded/.test(line)) console.log(`  ${line.trim()}`);
}

await pi.emit("session_shutdown");
mark("after session_shutdown");
report(steady);
if (storeArg) {
  console.log(`store kept at ${storeDir} — re-run with the same --store for a warm open`);
} else {
  rmSync(storeDir, { recursive: true, force: true });
}
