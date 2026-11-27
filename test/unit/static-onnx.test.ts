/**
 * What happens when a graph model is selected on a machine without its runtime.
 *
 * bekko ships 57 MB of weights and runs on onnxruntime-node, an optional peer
 * that `pi install` does not bring in. The order inside `loadGraph` is what
 * decides the cost of that mismatch: resolving the runtime first makes it one
 * failing `import`, resolving it after the download makes it 57 MB of weights
 * for a graph that cannot be opened. The loader is injectable so this file can
 * pin the order without uninstalling anything.
 */
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, describe, it } from "node:test";
import { findModel, type LocalModelSpec } from "../../src/model.ts";
import { loadGraph } from "../../src/static-onnx.ts";

const BEKKO = findModel("bekko")!;
const previous = process.env.PI_TOOLS_SEARCH_MODEL_CACHE;
const roots: string[] = [];
let cache = "";

before(() => {
  // Anything the loader writes lands here, so "nothing was fetched" is a
  // directory check instead of a network mock.
  cache = mkdtempSync(join(tmpdir(), "zvec-onnx-"));
  roots.push(cache);
  process.env.PI_TOOLS_SEARCH_MODEL_CACHE = cache;
});

after(() => {
  if (previous === undefined) delete process.env.PI_TOOLS_SEARCH_MODEL_CACHE;
  else process.env.PI_TOOLS_SEARCH_MODEL_CACHE = previous;
  for (const dir of roots) rmSync(dir, { recursive: true, force: true });
});

describe("loadGraph", () => {
  it("resolves the runtime before fetching any weights", async () => {
    const missing = () => Promise.reject(new Error("Cannot find module 'onnxruntime-node'"));
    await assert.rejects(loadGraph(BEKKO, missing), /Cannot find module/);
    assert.equal(existsSync(join(cache, "hotchpotch")), false, "nothing was downloaded");
  });

  it("rejects a static spec that carries no graph", async () => {
    const noGraph: LocalModelSpec = { ...BEKKO, onnxFile: undefined };
    let asked = false;
    const loader = () => {
      asked = true;
      return Promise.reject(new Error("unreachable"));
    };
    await assert.rejects(loadGraph(noGraph, loader), /static model without an onnxFile/);
    assert.equal(asked, false, "the spec is checked before the runtime is loaded");
  });
});
