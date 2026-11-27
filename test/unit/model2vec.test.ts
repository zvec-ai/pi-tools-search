/**
 * Reading zvec-grep's model cache instead of downloading a second copy.
 *
 * The probe is read-only and deliberately narrow: same repo, same revision,
 * same width, and both files present. Everything else has to fall back to our
 * own cache, because the store schema is built from the spec before any of this
 * runs — a table that disagrees with it is not a near miss, it is the wrong
 * model.
 */
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { after, describe, it } from "node:test";
import { findModel, type LocalModelSpec } from "../../src/model.ts";
import { findSharedWeights, reuseZvecGrep, zvecGrepModelRoot } from "../../src/model2vec.ts";

const POTION = findModel("potion")!;
const REVISION = POTION.revision!;
const roots: string[] = [];

function workspace(): string {
  const dir = mkdtempSync(join(tmpdir(), "zvec-zg-"));
  roots.push(dir);
  return dir;
}

after(() => {
  for (const dir of roots) rmSync(dir, { recursive: true, force: true });
});

/** One F32 `embeddings` tensor; the values are irrelevant to the probe. */
function writeTable(file: string, vocab: number, dim: number): void {
  const data = Buffer.alloc(vocab * dim * 4);
  const header = Buffer.from(
    JSON.stringify({
      embeddings: { dtype: "F32", shape: [vocab, dim], data_offsets: [0, data.length] },
    }),
  );
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(header.length));
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, Buffer.concat([length, header, data]));
}

/** zvec-grep's layout: model2vec/<repo with "--">/<revision>/… */
function layout(root: string, spec: LocalModelSpec, revision: string, dim: number): void {
  const dir = join(root, "model2vec", spec.id.replaceAll("/", "--"), revision);
  writeTable(join(dir, "model.safetensors"), 8, dim);
  mkdirSync(join(dir, "tokenizer"), { recursive: true });
  // The probe only checks presence; parsing happens in `loadStaticModel`.
  writeFileSync(join(dir, "tokenizer", "tokenizer.json"), "{}");
}

describe("zvecGrepModelRoot", () => {
  it("defaults to ~/.zvec-grep/models", () => {
    assert.equal(zvecGrepModelRoot({}, "/home/pi"), join("/home/pi", ".zvec-grep", "models"));
  });

  it("follows ZVEC_GREP_HOME, the only home knob zg reads", () => {
    assert.equal(
      zvecGrepModelRoot({ ZVEC_GREP_HOME: "/opt/zg" }, "/home/pi"),
      join("/opt/zg", "models"),
    );
  });
});

describe("reuseZvecGrep", () => {
  it("is on unless explicitly turned off", () => {
    assert.equal(reuseZvecGrep({}), true);
    assert.equal(reuseZvecGrep({ PI_TOOLS_SEARCH_REUSE_ZVEC_GREP: "1" }), true);
    for (const value of ["0", "false", "off", " OFF "]) {
      assert.equal(reuseZvecGrep({ PI_TOOLS_SEARCH_REUSE_ZVEC_GREP: value }), false, value);
    }
  });
});

describe("findSharedWeights", () => {
  it("finds the pinned revision in zvec-grep's layout", () => {
    const root = workspace();
    layout(root, POTION, REVISION, POTION.dim);
    const repo = join(root, "model2vec", "minishlab--potion-code-16M-v2", REVISION);
    assert.deepEqual(findSharedWeights(POTION, root), {
      weights: join(repo, "model.safetensors"),
      tokenizer: join(repo, "tokenizer", "tokenizer.json"),
    });
  });

  it("rejects another revision, another width and a missing tokenizer", () => {
    const otherRevision = workspace();
    layout(otherRevision, POTION, "0".repeat(40), POTION.dim);
    assert.equal(
      findSharedWeights(POTION, otherRevision),
      null,
      "an unpinned revision is a different model",
    );

    const narrow = workspace();
    layout(narrow, POTION, REVISION, 128);
    assert.equal(findSharedWeights(POTION, narrow), null, "the schema is built from spec.dim");

    const noTokenizer = workspace();
    writeTable(
      join(
        noTokenizer,
        "model2vec",
        "minishlab--potion-code-16M-v2",
        REVISION,
        "model.safetensors",
      ),
      8,
      POTION.dim,
    );
    assert.equal(findSharedWeights(POTION, noTokenizer), null);
  });

  it("ignores a model that is not a model2vec table", () => {
    const root = workspace();
    assert.equal(findSharedWeights(findModel("minilm")!, root), null);
    assert.equal(findSharedWeights(findModel("bekko")!, root), null);
  });

  it("returns null when zvec-grep was never installed", () => {
    assert.equal(findSharedWeights(POTION, join(workspace(), "missing")), null);
  });
});
