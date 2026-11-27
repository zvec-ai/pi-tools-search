/**
 * Dense embeddings via transformers.js.
 *
 * One loader for every registered model (`src/model.ts`): the spec says which
 * repo id to fetch, how to pool, which quantization to load and how many texts
 * to put through at once. What changes between models is configuration, not
 * code — except for the static families, which have no transformer to configure:
 * model2vec averages a safetensors table in `src/model2vec.ts`, and a static
 * model that ships its forward pass as a graph goes through
 * `src/static-onnx.ts`.
 *
 * The default is the bekko static table (`src/static-onnx.ts`), which needs
 * onnxruntime but no transformer; `EMBED_MODEL=potion` is the one that needs
 * neither this file nor onnxruntime, and is what the default falls back to on a
 * platform where onnxruntime cannot load. The transformer models are opt-in: MiniLM
 * is the one to pick when a 384-d mean-pooled baseline is wanted, and it costs
 * 487 MB.
 *
 * Weights are cached outside node_modules by default: transformers.js puts them
 * in `<package>/.cache`, which would make the extension directory ~500MB.
 */
import { homedir } from "node:os";
import { join } from "node:path";
import type * as TransformersModule from "@huggingface/transformers";
import { currentModelId, resolveModel, type EmbedFn, type LocalModelSpec } from "./model.ts";
import { createStaticEmbed } from "./model2vec.ts";
import { createOnnxStaticEmbed } from "./static-onnx.ts";

/**
 * transformers.js is an optional peer, not a dependency: the shipped static
 * tables (bekko, potion) need neither it nor a transformer pass, and keeping it
 * out of a fresh install is what keeps the download in the tens of MB. A session
 * that never names a transformer model must not pay for the import; one that
 * does gets a message it can act on instead of a bare MODULE_NOT_FOUND.
 */
type Transformers = typeof TransformersModule;
let transformers: Promise<Transformers> | null = null;

function runtime(): Promise<Transformers> {
  transformers ??= import("@huggingface/transformers").then(
    (module) => {
      module.env.cacheDir =
        process.env.PI_TOOLS_SEARCH_MODEL_CACHE ?? join(homedir(), ".cache", "pi-tools-search");
      return module;
    },
    (cause: unknown) => {
      throw new Error(
        "transformer models need the optional peer @huggingface/transformers " +
          "(`npm i @huggingface/transformers`); the shipped static models " +
          "(bekko, potion) run without it",
        { cause },
      );
    },
  );
  return transformers;
}

/** One pipeline per repo id: loading a 0.6B model twice would double the memory. */
const extractors = new Map<string, Promise<TransformersModule.FeatureExtractionPipeline>>();

async function getEmbedder(
  spec: LocalModelSpec,
): Promise<TransformersModule.FeatureExtractionPipeline> {
  let extractor = extractors.get(spec.id);
  if (!extractor) {
    const { pipeline, env } = await runtime();
    if (process.env.HF_MIRROR === "1") {
      env.remoteHost = "https://hf-mirror.com";
    }
    extractor = pipeline("feature-extraction", spec.id, {
      dtype: spec.dtype,
    }) as Promise<TransformersModule.FeatureExtractionPipeline>;
    extractors.set(spec.id, extractor);
  }
  return extractor;
}

/**
 * The embedder for one model. Idempotent per spec: the returned function shares
 * the underlying pipeline, so two stores built from the same model load it once.
 */
export function createEmbed(spec: LocalModelSpec): EmbedFn {
  if (spec.onnxFile) return createOnnxStaticEmbed(spec);
  if (spec.family === "static") return createStaticEmbed(spec);
  return async (texts) => {
    const pipe = await getEmbedder(spec);
    const out: number[][] = [];
    for (let i = 0; i < texts.length; i += spec.batch) {
      const batch = texts.slice(i, i + spec.batch);
      // `normalize` makes cosine a dot product, which is what the index assumes;
      // `pooling` is per model — `last_token` for decoders, `mean` for encoders.
      const tensor = await pipe(batch, { pooling: spec.pooling, normalize: true });
      out.push(...(tensor.tolist() as number[][]));
    }
    return out;
  };
}

/**
 * The model `EMBED_MODEL` names, which is the one an unconfigured caller gets.
 * Resolved on each call: the variable is read where it is used, not at import.
 */
export function defaultSpec(): LocalModelSpec {
  return resolveModel(currentModelId());
}

/** The default embedder, created on first use and shared afterwards. */
let defaultEmbedder: EmbedFn | null = null;

export function defaultEmbed(): EmbedFn {
  defaultEmbedder ??= createEmbed(defaultSpec());
  return defaultEmbedder;
}
