/**
 * Does this host resolve the default embedder to a model it can actually run?
 *
 * `chooseModel` is the only place the platform decision is made, and the unit
 * suite can only reach it with an injected host: `onnxruntime-node` ships the
 * same `linux/x64` binding to every Linux and no `darwin/x64` binding at all, so
 * a glibc runner never takes the musl branch and an arm64 mac never takes the
 * arch-gap branch. This is the check that runs where those branches are real —
 * inside `node:22-alpine`, on an Intel macOS runner — and it needs no weights,
 * because `selectBackend` defers the model import until the first embed.
 */
import { FALLBACK_MODEL_ID, probeOnnxRuntime, selectBackend } from "../src/backend.ts";
import { DEFAULT_MODEL_ID } from "../src/model.ts";

function fail(message: string): never {
  console.error(`[check-host-fallback] FAIL: ${message}`);
  process.exit(1);
}

const explicit = process.env.EMBED_MODEL?.trim();
if (explicit) {
  // A named model is a decision and `chooseModel` deliberately refuses to
  // second-guess it, so there is no fallback left to check.
  console.log(
    `[check-host-fallback] EMBED_MODEL=${explicit} is explicit; nothing to fall back from`,
  );
} else {
  const probe = probeOnnxRuntime();
  const warnings: string[] = [];
  const backend = selectBackend({}, (message) => warnings.push(message));
  console.log(`[check-host-fallback] host: ${process.platform}-${process.arch}, probe: ${probe}`);
  console.log(`[check-host-fallback] backend: ${backend.name} ${backend.modelId}`);
  for (const warning of warnings) console.log(`[check-host-fallback] warning: ${warning}`);

  const expected = probe === "loadable" ? DEFAULT_MODEL_ID : FALLBACK_MODEL_ID;
  if (backend.modelId !== expected) {
    fail(`the probe says "${probe}", so the default should be ${expected}, got ${backend.modelId}`);
  }
  if (probe !== "loadable" && warnings.length !== 1) {
    fail(`fell back with ${warnings.length} warnings; a swap nobody is told about is a downgrade`);
  }
  console.log("[check-host-fallback] OK");
}
