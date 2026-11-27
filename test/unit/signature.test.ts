import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { DEFAULT_MODEL_ID } from "../../src/model.ts";
import { corpusSignature, type ToolDocument } from "../../src/signature.ts";

const docs = (entries: Array<[string, string]>): ToolDocument[] =>
  entries.map(([id, text]) => ({ id, text }));

/** Any fixed id; the hash only needs one that is not the default. */
const MODEL = "test/unit-model";

const CORPUS = docs([
  ["send_email", "send an email message to a recipient"],
  ["get_weather", "get the current weather for a city"],
  ["run_sql", "execute a read-only sql query"],
]);

describe("corpusSignature", () => {
  it("is stable for the same corpus", () => {
    assert.equal(corpusSignature(CORPUS), corpusSignature(CORPUS));
    assert.equal(corpusSignature(CORPUS), corpusSignature([...CORPUS]));
  });

  it("ignores the order documents arrive in", () => {
    // MCP servers connect concurrently, so the host registry is not order-stable.
    const shuffled = [CORPUS[2], CORPUS[0], CORPUS[1]];
    assert.equal(corpusSignature(shuffled), corpusSignature(CORPUS));
  });

  it("sees a text edit that keeps the byte count", () => {
    const edited = docs([
      ["send_email", "send an email message to a recipient"],
      ["get_weather", "get the current weather for a cty!"],
      ["run_sql", "execute a read-only sql query"],
    ]);
    assert.equal(edited[1].text.length, CORPUS[1].text.length);
    assert.notEqual(corpusSignature(edited), corpusSignature(CORPUS));
  });

  it("sees a member added or removed", () => {
    const withExtra = [...CORPUS, { id: "ping", text: "ping" }];
    assert.notEqual(corpusSignature(withExtra), corpusSignature(CORPUS));
    assert.notEqual(corpusSignature(CORPUS.slice(0, 2)), corpusSignature(CORPUS));
  });

  it("sees an id change even when the text is unchanged", () => {
    const renamed = docs([
      ["send_message", "send an email message to a recipient"],
      ["get_weather", "get the current weather for a city"],
      ["run_sql", "execute a read-only sql query"],
    ]);
    assert.notEqual(corpusSignature(renamed), corpusSignature(CORPUS));
  });

  it("keys on the model, so vectors are never reused across models", () => {
    assert.notEqual(
      corpusSignature(CORPUS, "Xenova/all-MiniLM-L6-v2"),
      corpusSignature(CORPUS, MODEL),
    );
  });

  it("keys on the index layout, so a tokenizer change rebuilds", () => {
    assert.equal(corpusSignature(CORPUS, MODEL), corpusSignature(CORPUS, MODEL, ""));
    assert.notEqual(
      corpusSignature(CORPUS, MODEL, "fts:standard|lowercase+stemmer|"),
      corpusSignature(CORPUS, MODEL, "fts:ngram|lowercase+stemmer|ngram_max=3,ngram_min=3"),
    );
    assert.notEqual(corpusSignature(CORPUS, MODEL, "fts:jieba"), corpusSignature(CORPUS, MODEL));
  });

  it("defaults to the configured model id", () => {
    assert.equal(corpusSignature(CORPUS), corpusSignature(CORPUS, DEFAULT_MODEL_ID));
  });

  it("reads EMBED_MODEL when called, not when the module loaded", () => {
    // A host may set the variable after importing the package, so the default
    // has to be resolved per call rather than snapshotted at import time.
    const before = process.env.EMBED_MODEL;
    try {
      process.env.EMBED_MODEL = "test/late-bound-model";
      assert.equal(corpusSignature(CORPUS), corpusSignature(CORPUS, "test/late-bound-model"));
      assert.notEqual(corpusSignature(CORPUS), corpusSignature(CORPUS, DEFAULT_MODEL_ID));
    } finally {
      if (before === undefined) delete process.env.EMBED_MODEL;
      else process.env.EMBED_MODEL = before;
    }
  });

  it("distinguishes an empty corpus from a non-empty one, and is a short string", () => {
    const signature = corpusSignature(CORPUS);
    assert.equal(typeof signature, "string");
    assert.ok(signature.length > 0 && signature.length <= 7);
    assert.ok(/^[0-9a-z]+$/.test(signature), `${signature} should be base36`);
    assert.notEqual(corpusSignature([]), signature);
    assert.equal(corpusSignature([]), corpusSignature([]));
  });

  it("sees the second dense view being added or reworded", () => {
    // The `names` field holds its own vectors: a store built from one view must
    // never be reopened for a corpus whose view differs.
    const withNames = CORPUS.map((doc) => ({
      ...doc,
      names: doc.text.split(" ").slice(0, 2).join(" "),
    }));
    assert.notEqual(corpusSignature(withNames), corpusSignature(CORPUS));
    const reworded = withNames.map((doc, index) =>
      index === 0 ? { ...doc, names: `${doc.names ?? ""} x` } : doc,
    );
    assert.notEqual(corpusSignature(reworded), corpusSignature(withNames));
  });

  it("ignores an absent `names` but not an empty one", () => {
    assert.equal(corpusSignature(CORPUS), corpusSignature(CORPUS.map((doc) => ({ ...doc }))));
    const empty = CORPUS.map((doc) => ({ ...doc, names: "" }));
    assert.notEqual(corpusSignature(empty), corpusSignature(CORPUS));
  });

  it("keeps text and names in separate fields, not concatenated", () => {
    // `id|text|names` must not collide with `id|textnames|`.
    const split = [{ id: "a", text: "one", names: "two" }];
    const joined = [{ id: "a", text: "onetwo" }];
    assert.notEqual(corpusSignature(split), corpusSignature(joined));
  });
});
