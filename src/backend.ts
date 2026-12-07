/**
 * Which embedder the index uses, decided once per install.
 *
 * Two kinds of dense channel, one ranker:
 *
 *   local   one of the models in `src/model.ts`, picked with `EMBED_MODEL` —
 *           bekko (256-d, static INT8 ONNX, 52 MB, the shipped default), the
 *           dependency-free potion-code 16M (256-d, static, 34 MB), the
 *           multilingual MiniLM (384-d, 487 MB), Qwen3-Embedding 0.6B (1024-d)
 *           or EmbeddingGemma 300M (768-d). No network once the weights are
 *           cached, and the two transformer families need the optional peers.
 *   bailian `qwen3.7-text-embedding` over HTTP — 1024-d, +11.75pp R@1 on the
 *           BFCL corpus, but every tool description and query leaves the
 *           machine and each query waits on a round trip.
 *
 * The backend also carries the things that only make sense per model: the
 * prefixes (Qwen3 wants an instruction on the query, EmbeddingGemma wants one on
 * the document as well, MiniLM wants neither) and the fusion weights (re-fitted
 * to 0.70/0.15/0.15 for the stronger remote embedder — see §5.3).
 *
 * Kept out of `zvec-index.ts` so the index stays a ranker and the choice stays a
 * configuration: a caller passes `embedFn`/`modelId`/`docPrefix` explicitly, and
 * nothing in the index knows what a vendor is.
 */
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  DEFAULT_MODEL_ID,
  currentModelId,
  findModel,
  resolveModel,
  type EmbedFn,
  type LocalModelSpec,
} from "./model.ts";
import { HYBRID_WEIGHTS, type FusionWeights } from "./fusion.ts";
import {
  REMOTE_QUERY_PREFIX,
  createRemoteEmbedder,
  remoteOptionsFromEnv,
  type RemoteEmbedder,
} from "./remote-embedder.ts";
import { installHint } from "./static-onnx.ts";

export const REMOTE_BACKEND = "bailian";

/**
 * Weights measured for the remote embedder: `0.70 full / 0.15 names / 0.15
 * lexical`. A stronger dense channel needs less help from the surface-form
 * lists — refitting moved R@1 from 69.9 to 74.6 — and 0.70–0.85 is a plateau
 * (paired difference inside 1pp with a CI that crosses 0), so this sits at the
 * near end rather than the extreme.
 */
export const REMOTE_WEIGHTS: FusionWeights = { dense: 0.7, name: 0.15, lexical: 0.15 };

export interface EmbedderBackend {
  /** `local` or `bailian`. */
  name: "local" | "bailian";
  /** Mixed into the corpus signature, so two models never share a store. */
  modelId: string;
  /** The registered local model; absent on the remote backend. */
  model?: LocalModelSpec;
  /** Prepended to search queries on the dense side; empty for symmetric models. */
  queryPrefix: string;
  /** Prepended to every document on the dense side; EmbeddingGemma only. */
  docPrefix: string;
  /** Default fusion weights for a store built by this backend. */
  weights: FusionWeights;
  /** Undefined means the lazy transformers.js default in `zvec-index.ts`. */
  embedFn?: EmbedFn;
  /** Live request counters, for `/pi-tools-status`; remote only. */
  remote?: RemoteEmbedder;
  /** Why the requested backend was not used, if it was not. */
  warning?: string;
}

/**
 * `createEmbed` behind a dynamic import.
 *
 * `backend.ts` is imported at load time by the extension, and only the model
 * registry is cheap to load: transformers.js costs about a second and drags in
 * onnxruntime, while a static model2vec table is 32 MB of floats. A session
 * that ranks with BM25 alone, or a host that brings its own embedder, must not
 * pay for either.
 */
export function localEmbed(spec: LocalModelSpec): EmbedFn {
  let ready: Promise<EmbedFn> | null = null;
  return (texts) =>
    (ready ??= import("./embedder.ts").then((module) => module.createEmbed(spec))).then((embed) =>
      embed(texts),
    );
}

/**
 * Fusion weights per local model, where the shipped 0.20/0.40/0.40 is wrong.
 *
 * The shipped split was fitted for 384-d MiniLM, where the dense channel and
 * BM25 carry comparable signal. A stronger embedder needs less help from the
 * surface-form lists — but not uniformly, and not in the direction the overall
 * table first suggests. `benchmarks/REPORT.md` §5.5 measures every local model
 * at both splits, paired on 1,710 queries:
 *
 *   MiniLM  0.20 wins R@8 by 3.51pp [+2.46, +4.50] — the dense channel is the
 *           weak one, and the weights say so;
 *   potion  0.20 wins R@8 by 1.75pp [+0.94, +2.57];
 *   bekko   0.20 wins R@8 by 0.94pp [+0.00, +1.87] and R@1 is flat either way;
 *   Gemma   0.70 wins R@1 by 1.35pp but loses R@8 by 1.11pp [+0.41, +1.81],
 *           so the difference that decides is the one it loses;
 *   Qwen3   0.70 wins R@1 by 1.81pp [+0.18, +3.51] with R@4 and R@8 unchanged.
 *
 * Only Qwen3 gets an override: it is the one model where a different split is
 * better on a metric and not measurably worse on any. Everything else stays at
 * 0.20/0.40/0.40, because a second number that does not move R@8 is a knob
 * without a payoff.
 */
const WEIGHTS_BY_MODEL: Readonly<Record<string, FusionWeights>> = {
  "onnx-community/Qwen3-Embedding-0.6B-ONNX": { dense: 0.7, name: 0.15, lexical: 0.15 },
};

/** The weights a store built with `model` should default to. */
export function weightsFor(model: LocalModelSpec): FusionWeights {
  return WEIGHTS_BY_MODEL[model.id] ?? HYBRID_WEIGHTS;
}

/** The static table a platform without a loadable ONNX runtime falls back to. */
export const FALLBACK_MODEL_ID = "minishlab/potion-code-16M-v2";

/** Result of probing the ONNX runtime: usable, or one of three ways it is not. */
export type OnnxRuntimeProbe = "loadable" | "missing" | "no-binary" | "musl";

/** How the probe failed; `chooseModel` words its warning accordingly. */
export type OnnxUnavailable = Exclude<OnnxRuntimeProbe, "loadable">;

/**
 * The host the probe inspects. Injectable so the musl branch is testable off
 * Alpine: the tarball hands every Linux the same file, and only the libc says
 * whether that file can be loaded.
 */
export interface OnnxHost {
  platform: NodeJS.Platform;
  arch: string;
  /** `glibcVersionRuntime`; absent on musl, and on every non-Linux platform. */
  glibcVersionRuntime?: string;
}

/**
 * The glibc this process runs on, or nothing when it does not run on glibc.
 *
 * Node's diagnostic report is the cheapest libc question answerable without
 * spawning `ldd` or parsing `/etc/os-release`, and `header.glibcVersionRuntime`
 * is the field `detect-libc` reads for the same purpose: a version on glibc,
 * absent on musl. Only Linux is asked — no other platform has a second libc to
 * be mistaken for — which also keeps the ~15 ms `getReport()` off their path.
 */
function glibcVersionRuntime(): string | undefined {
  if (process.platform !== "linux") return undefined;
  const report = process.report.getReport() as { header?: { glibcVersionRuntime?: string } };
  return report.header?.glibcVersionRuntime;
}

/**
 * Whether `onnxruntime-node` can load here, and when it cannot, why.
 *
 * The package is one tarball holding a `bin/napi-v6/<platform>/<arch>` directory
 * per target, and its binding hard-codes that path. A supported OS with an
 * unsupported arch — Intel macOS — therefore installs cleanly and only fails at
 * `import`. Resolving the package and looking for the one file it will require
 * turns that into a decision made before anything is downloaded, rather than a
 * stack trace on the first search.
 *
 * The three failures need three different pieces of advice, so they are told
 * apart. `missing` means the optional dependency never landed — a failed
 * download, `--omit=optional` — and one command repairs it; blaming the platform
 * for that sends the user looking for a binary that ships in the tarball they do
 * not have. `no-binary` is a platform gap that no install can fix. `musl` is the
 * gap the file check cannot see: `linux/x64` and `linux/arm64` are both in the
 * tarball, so an Alpine container finds the binding, calls itself loadable, and
 * only dies on `ld-linux-x86-64.so.2` when the first search opens a graph.
 */
export function probeOnnxRuntime(
  host: OnnxHost = {
    platform: process.platform,
    arch: process.arch,
    glibcVersionRuntime: glibcVersionRuntime(),
  },
): OnnxRuntimeProbe {
  let resolved: string;
  try {
    resolved = import.meta.resolve("onnxruntime-node/package.json");
  } catch {
    return "missing";
  }
  if (!resolved.startsWith("file:")) return "missing";
  const binding = join(
    dirname(fileURLToPath(resolved)),
    "bin",
    "napi-v6",
    host.platform,
    host.arch,
    "onnxruntime_binding.node",
  );
  if (!existsSync(binding)) return "no-binary";
  return host.platform === "linux" && !host.glibcVersionRuntime ? "musl" : "loadable";
}

/**
 * Why the runtime cannot be used, in words that point at a fix.
 *
 * Three situations reach `chooseModel` and each has exactly one useful thing to
 * say: a missing install has a command, musl has neither a command nor a binary
 * to wait for, and an arch gap names the pair that is absent from the tarball.
 */
function unavailableReason(unavailable: OnnxUnavailable | undefined): string {
  if (unavailable === "missing") {
    return `onnxruntime-node is not installed (\`${installHint()}\` installs it)`;
  }
  if (unavailable === "musl") {
    return "onnxruntime-node publishes no musl build, and this Linux runs on musl";
  }
  return `onnxruntime-node has no prebuilt binary for ${process.platform}-${process.arch}`;
}

/**
 * `model`, unless it is a graph model this platform cannot run.
 *
 * Narrow on purpose: the swap applies to the implicit default only. Naming a
 * model with `EMBED_MODEL` is a decision, and a decision gets the error from
 * `static-onnx.ts` instead of a quiet move to a 34 MB table whose vocabulary is
 * English-only.
 */
export function chooseModel(
  model: LocalModelSpec,
  options: {
    available: boolean;
    explicit: boolean;
    /** Read only when `available` is false; absent means the platform gap. */
    unavailable?: OnnxUnavailable;
    warn?: (message: string) => void;
  },
): LocalModelSpec {
  if (!model.onnxFile || options.explicit || options.available) return model;
  const fallback = findModel(FALLBACK_MODEL_ID) ?? model;
  options.warn?.(
    `${unavailableReason(options.unavailable)}, so ${model.id} cannot run here; ` +
      `using ${fallback.id} instead ` +
      "(34 MB, English-only vocabulary). Set EMBED_MODEL to choose another model.",
  );
  return fallback;
}

/**
 * A local backend for `name` — an alias from `src/model.ts` or a full repo id.
 *
 * An unregistered id still works: `resolveModel` falls back to mean pooling and
 * fp32, which is what the pre-registry code hard-coded, so `EMBED_MODEL` keeps
 * accepting any transformers.js repo.
 *
 * `available` and `explicit` exist for the platform fallback in `chooseModel`:
 * tests pass them, the extension lets them default.
 */
export function localBackend(
  name?: string,
  options: {
    /** `EMBED_MODEL` was set, so a graph model that cannot run must fail loudly. */
    explicit?: boolean;
    /** Overrides the ONNX runtime probe; tests only. */
    available?: boolean;
    warn?: (message: string) => void;
  } = {},
): EmbedderBackend {
  // An override says whether the runtime loads but not why, so it keeps the
  // platform-gap wording `chooseModel` falls back to.
  let probed: OnnxRuntimeProbe = "no-binary";
  if (options.available === undefined) probed = probeOnnxRuntime();
  else if (options.available) probed = "loadable";
  const model = chooseModel(resolveModel(name ?? currentModelId()), {
    available: probed === "loadable",
    unavailable: probed === "loadable" ? undefined : probed,
    explicit: options.explicit ?? false,
    warn: options.warn,
  });
  return {
    name: "local",
    modelId: model.id,
    model,
    queryPrefix: model.queryPrefix,
    docPrefix: model.docPrefix,
    weights: weightsFor(model),
    embedFn: localEmbed(model),
  };
}

/**
 * Read `PI_TOOLS_SEARCH_EMBEDDER` and `EMBED_MODEL` (plus the `BAILIAN_*` knobs) into a
 * backend.
 *
 * Deliberately forgiving: an unknown value or a missing key logs one line and
 * keeps a local embedder, because a retrieval extension that refuses to start
 * over a typo is worse than one that stays local. `warn` is where that line
 * goes; the extension passes `console.warn`.
 */
export function selectBackend(
  env: NodeJS.ProcessEnv = process.env,
  warn?: (message: string) => void,
): EmbedderBackend {
  const requested = env.PI_TOOLS_SEARCH_EMBEDDER?.trim().toLowerCase();
  const modelName = env.EMBED_MODEL?.trim() || DEFAULT_MODEL_ID;
  // An explicit name is a choice: if that model cannot run here, say so rather
  // than swapping it for the fallback.
  const explicit = Boolean(env.EMBED_MODEL?.trim());

  if (!requested || requested === "local") {
    // A misspelt alias is the likeliest reason to end up here, and the fallback
    // silently assumes mean pooling — say so rather than ranking mysteriously.
    if (env.EMBED_MODEL?.trim() && !findModel(env.EMBED_MODEL)) {
      warn?.(
        `unknown EMBED_MODEL "${env.EMBED_MODEL.trim()}"; loading it as a plain transformers.js repo (mean pooling, fp32)`,
      );
    }
    return localBackend(modelName, { explicit, warn });
  }

  if (requested !== REMOTE_BACKEND) {
    warn?.(`unknown PI_TOOLS_SEARCH_EMBEDDER "${requested}"; using the local embedder`);
    return localBackend(modelName, { explicit, warn });
  }

  const apiKey = env.BAILIAN_API_KEY?.trim();
  if (!apiKey) {
    return {
      ...localBackend(modelName, { explicit, warn }),
      warning: "PI_TOOLS_SEARCH_EMBEDDER=bailian needs BAILIAN_API_KEY; using the local embedder",
    };
  }

  const remote = createRemoteEmbedder(remoteOptionsFromEnv(env, apiKey));
  return {
    name: "bailian",
    modelId: remote.id,
    queryPrefix: REMOTE_QUERY_PREFIX,
    docPrefix: "",
    weights: REMOTE_WEIGHTS,
    embedFn: remote.embed,
    remote,
  };
}
