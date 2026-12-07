/**
 * Which embedder an environment asks for, and what it costs when the answer is
 * "not that one": a local model must stay the default, a model named in
 * `EMBED_MODEL` must arrive with its own pooling, prefixes and weights, and a
 * misconfigured backend must degrade with a warning instead of refusing to load.
 */
import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { HYBRID_WEIGHTS } from "../../src/fusion.ts";
import { REMOTE_QUERY_PREFIX, DEFAULT_REMOTE_MODEL } from "../../src/remote-embedder.ts";
import {
  FALLBACK_MODEL_ID,
  REMOTE_WEIGHTS,
  chooseModel,
  localBackend,
  probeOnnxRuntime,
  selectBackend,
} from "../../src/backend.ts";
import {
  DEFAULT_MODEL_ID,
  GEMMA_DOC_PREFIX,
  GEMMA_QUERY_PREFIX,
  QWEN_INSTRUCT,
  resolveModel,
} from "../../src/model.ts";

/**
 * The model a bare `selectBackend({})` lands on here.
 *
 * `chooseModel` swaps the graph default for the static table wherever the ONNX
 * runtime cannot run — musl, Intel macOS — so the suite has to expect the same
 * decision on every runner rather than only on the ones that happen to have
 * glibc and a prebuilt binding. What the shipped default *is* stays pinned by
 * the `chooseModel` cases below, which pass `available` in.
 */
const HOST_DEFAULT_MODEL_ID =
  probeOnnxRuntime() === "loadable" ? DEFAULT_MODEL_ID : FALLBACK_MODEL_ID;

/**
 * The warnings that are about the value under test.
 *
 * `selectBackend` also warns whenever the host cannot run the graph default and
 * swaps in the static fallback. That is a property of the runner rather than of
 * the environment being examined, and on musl or Intel macOS it lands in every
 * call — so a case about the backend name has to look past it.
 */
function ignoringFallback(warnings: string[]): string[] {
  return warnings.filter((message) => !message.includes(FALLBACK_MODEL_ID));
}

describe("selectBackend", () => {
  it("stays local when nothing is configured", () => {
    const backend = selectBackend({});
    assert.equal(backend.name, "local");
    assert.equal(backend.modelId, HOST_DEFAULT_MODEL_ID);
    assert.equal(backend.model?.id, HOST_DEFAULT_MODEL_ID);
    assert.deepEqual(backend.weights, HYBRID_WEIGHTS);
    assert.equal(backend.queryPrefix, "");
    assert.equal(backend.docPrefix, "", "MiniLM is symmetric");
    assert.equal(typeof backend.embedFn, "function", "the lazy local embedder");
    assert.equal(backend.remote, undefined);
    assert.equal(backend.warning, undefined);
  });

  it("treats PI_TOOLS_SEARCH_EMBEDDER=local as the default rather than an error", () => {
    const warnings: string[] = [];
    const backend = selectBackend({ PI_TOOLS_SEARCH_EMBEDDER: "local" }, (m) => warnings.push(m));
    assert.equal(backend.name, "local");
    assert.deepEqual(ignoringFallback(warnings), []);
  });

  it("ignores an unknown backend, with one warning", () => {
    const warnings: string[] = [];
    const backend = selectBackend({ PI_TOOLS_SEARCH_EMBEDDER: "openai" }, (m) => warnings.push(m));
    assert.equal(backend.name, "local");
    const aboutTheBackend = ignoringFallback(warnings);
    assert.equal(aboutTheBackend.length, 1);
    assert.match(aboutTheBackend[0], /unknown PI_TOOLS_SEARCH_EMBEDDER "openai"/);
  });

  it("keeps a local embedder when the remote backend has no key", () => {
    const backend = selectBackend({ PI_TOOLS_SEARCH_EMBEDDER: "bailian" });
    assert.equal(backend.name, "local");
    assert.equal(typeof backend.embedFn, "function");
    assert.match(backend.warning ?? "", /BAILIAN_API_KEY/);
  });

  it("builds the remote backend from env when the key is present", () => {
    const backend = selectBackend({
      PI_TOOLS_SEARCH_EMBEDDER: "bailian",
      BAILIAN_API_KEY: "sk-test",
    });
    assert.equal(backend.name, "bailian");
    assert.equal(backend.modelId, `bailian:${DEFAULT_REMOTE_MODEL}@1024`);
    assert.equal(backend.queryPrefix, REMOTE_QUERY_PREFIX);
    assert.equal(backend.docPrefix, "");
    assert.equal(backend.model, undefined, "no local model is loaded for the remote backend");
    assert.deepEqual(backend.weights, REMOTE_WEIGHTS);
    assert.equal(typeof backend.embedFn, "function");
    assert.deepEqual(backend.remote?.usage, {
      requests: 0,
      cacheHits: 0,
      tokens: 0,
      retries: 0,
      failures: 0,
    });
    assert.equal(backend.warning, undefined);
  });

  it("honours the model and width overrides in the cache key", () => {
    const backend = selectBackend({
      PI_TOOLS_SEARCH_EMBEDDER: " bailian ",
      BAILIAN_API_KEY: " sk-test ",
      BAILIAN_EMBED_MODEL: "text-embedding-v4",
      BAILIAN_EMBED_DIM: "512",
    });
    assert.equal(backend.name, "bailian");
    assert.equal(backend.modelId, "bailian:text-embedding-v4@512");
  });

  it("carries the shipped weights without a query instruction", () => {
    const local = localBackend();
    assert.equal(local.modelId, selectBackend({}).modelId);
    assert.deepEqual(local.weights, HYBRID_WEIGHTS);
    assert.equal(local.queryPrefix, "");
  });
});

describe("localBackend", () => {
  it("resolves the model aliases the docs advertise", () => {
    for (const alias of ["potion", "potion-code-16m-v2"]) {
      const backend = localBackend(alias);
      assert.equal(backend.modelId, "minishlab/potion-code-16M-v2", alias);
      assert.equal(backend.model?.family, "static", alias);
      assert.equal(backend.model?.dim, 256, alias);
      assert.equal(backend.queryPrefix, "", "a static table is symmetric");
      assert.equal(backend.docPrefix, "");
      assert.deepEqual(backend.weights, HYBRID_WEIGHTS, "the shipped split, and it wins R@8 here");
    }
    for (const alias of ["qwen3", "local/qwen3-embedding-0.6b"]) {
      const backend = localBackend(alias);
      assert.equal(backend.modelId, "onnx-community/Qwen3-Embedding-0.6B-ONNX", alias);
      assert.equal(backend.model?.pooling, "last_token", "a decoder is not mean-pooled");
      assert.equal(backend.model?.dim, 1024);
      assert.equal(backend.queryPrefix, QWEN_INSTRUCT);
      assert.equal(backend.docPrefix, "", "Qwen3 prefixes the query only");
      // The one model with a fitted split of its own: §5.5 measures +1.81pp R@1
      // for 0.70/0.15/0.15 with R@4 and R@8 unchanged.
      assert.deepEqual(backend.weights, { dense: 0.7, name: 0.15, lexical: 0.15 }, alias);
    }
  });

  it("carries EmbeddingGemma's document prompt, which the store key has to see", () => {
    const backend = localBackend("local/embeddinggemma-300m");
    assert.equal(backend.modelId, "onnx-community/embeddinggemma-300m-ONNX");
    assert.equal(backend.queryPrefix, GEMMA_QUERY_PREFIX);
    assert.equal(backend.docPrefix, GEMMA_DOC_PREFIX);
    assert.equal(backend.model?.dim, 768);
  });

  it("lets EMBED_MODEL pick the model for a local install", () => {
    const warnings: string[] = [];
    const backend = selectBackend({ EMBED_MODEL: "potion" }, (m) => warnings.push(m));
    assert.equal(backend.modelId, "minishlab/potion-code-16M-v2");
    assert.equal(backend.warning, undefined);
    assert.deepEqual(warnings, []);
  });

  it("keeps an unregistered repo id loadable, and says what it assumes", () => {
    const warnings: string[] = [];
    const backend = selectBackend({ EMBED_MODEL: "some-org/some-embedder" }, (m) =>
      warnings.push(m),
    );
    assert.equal(backend.modelId, "some-org/some-embedder");
    assert.equal(backend.model?.pooling, "mean", "the pre-registry default");
    assert.equal(backend.model?.dtype, "fp32");
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], /unknown EMBED_MODEL "some-org\/some-embedder"/);
  });
});

describe("probeOnnxRuntime", () => {
  // The tarball ships `linux/x64` and `linux/arm64` to every Linux, so the file
  // check alone cannot tell a glibc host from a musl one; only the libc field
  // can. Injecting the host is what makes that branch testable off Alpine.
  it("reports musl on a Linux whose report carries no glibc version", () => {
    assert.equal(probeOnnxRuntime({ platform: "linux", arch: "x64" }), "musl");
    assert.equal(probeOnnxRuntime({ platform: "linux", arch: "arm64" }), "musl");
  });

  it("reports a glibc Linux as loadable, because that binding does load", () => {
    assert.equal(
      probeOnnxRuntime({ platform: "linux", arch: "x64", glibcVersionRuntime: "2.39" }),
      "loadable",
    );
    assert.equal(
      probeOnnxRuntime({ platform: "linux", arch: "arm64", glibcVersionRuntime: "2.31" }),
      "loadable",
    );
  });

  it("never asks the libc question off Linux", () => {
    assert.equal(
      probeOnnxRuntime({ platform: "darwin", arch: "arm64" }),
      "loadable",
      "no glibc field, and darwin/arm64 is in the tarball",
    );
    assert.equal(probeOnnxRuntime({ platform: "win32", arch: "x64" }), "loadable");
  });

  it("names the arch gap when the binding is absent from the tarball", () => {
    assert.equal(probeOnnxRuntime({ platform: "darwin", arch: "x64" }), "no-binary");
    assert.equal(probeOnnxRuntime({ platform: "linux", arch: "s390x" }), "no-binary");
  });

  it("reads the running host when none is injected", () => {
    const probe = probeOnnxRuntime();
    assert.ok(
      ["loadable", "missing", "no-binary", "musl"].includes(probe),
      `unexpected probe result: ${probe}`,
    );
  });
});

describe("chooseModel", () => {
  const bekko = resolveModel("bekko");
  const potion = resolveModel("potion");

  it("falls back to potion when the default graph cannot load", () => {
    const warnings: string[] = [];
    const model = chooseModel(bekko, {
      available: false,
      explicit: false,
      warn: (message) => warnings.push(message),
    });
    assert.equal(model.id, FALLBACK_MODEL_ID);
    assert.equal(model.onnxFile, undefined, "the fallback needs no runtime");
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], /no prebuilt binary for \S+/);
    assert.match(warnings[0], /using minishlab\/potion-code-16M-v2 instead/);
  });

  it("blames the missing install, not the platform, when that is the reason", () => {
    const warnings: string[] = [];
    const model = chooseModel(bekko, {
      available: false,
      unavailable: "missing",
      explicit: false,
      warn: (message) => warnings.push(message),
    });
    assert.equal(model.id, FALLBACK_MODEL_ID);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], /onnxruntime-node is not installed/);
    assert.match(warnings[0], /npm i onnxruntime-node/);
    assert.match(warnings[0], /using minishlab\/potion-code-16M-v2 instead/);
    assert.doesNotMatch(warnings[0], /no prebuilt binary/);
  });

  it("names the libc, not the arch, on a musl host that has the binding", () => {
    const warnings: string[] = [];
    const model = chooseModel(bekko, {
      available: false,
      unavailable: "musl",
      explicit: false,
      warn: (message) => warnings.push(message),
    });
    assert.equal(model.id, FALLBACK_MODEL_ID);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], /publishes no musl build/);
    assert.match(warnings[0], /this Linux runs on musl/);
    assert.match(warnings[0], /using minishlab\/potion-code-16M-v2 instead/);
    // The arch is in the tarball, so the two other explanations are both wrong.
    assert.doesNotMatch(warnings[0], /no prebuilt binary/);
    assert.doesNotMatch(warnings[0], /not installed/);
  });

  it("keeps a named model, so the error lands where the decision was made", () => {
    const warnings: string[] = [];
    const model = chooseModel(bekko, {
      available: false,
      explicit: true,
      warn: (message) => warnings.push(message),
    });
    assert.equal(model.id, bekko.id);
    assert.deepEqual(warnings, []);
  });

  it("leaves a table that needs no runtime alone", () => {
    assert.equal(chooseModel(potion, { available: false, explicit: false }).id, potion.id);
  });

  it("keeps the default when the runtime loads", () => {
    assert.equal(chooseModel(bekko, { available: true, explicit: false }).id, DEFAULT_MODEL_ID);
  });

  it("reaches the same decision through localBackend", () => {
    const warnings: string[] = [];
    const backend = localBackend("bekko", {
      available: false,
      warn: (message) => warnings.push(message),
    });
    assert.equal(backend.modelId, FALLBACK_MODEL_ID);
    assert.equal(backend.model?.family, "static");
    assert.deepEqual(backend.weights, HYBRID_WEIGHTS);
    assert.equal(warnings.length, 1);
  });
});
