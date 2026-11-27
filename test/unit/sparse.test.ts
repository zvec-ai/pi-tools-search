import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { SparseSpace, tokenize, tokenizeContent } from "../../src/sparse.ts";
import type { SparseSpaceJSON } from "../../src/sparse.ts";

/** Sum of squares; the space L2-normalizes every vector it emits. */
function squaredNorm(vector: Record<number, number>): number {
  return Object.values(vector).reduce((sum, value) => sum + value * value, 0);
}

describe("tokenize", () => {
  it("keeps underscores and digits inside a token and lowercases it", () => {
    assert.deepEqual(tokenize("run_SQL v2"), ["run_sql", "v2"]);
  });

  it("splits a CJK run into bigrams", () => {
    assert.deepEqual(tokenize("发邮件"), ["发邮", "邮件"]);
  });

  it("keeps a lone CJK character, which has no bigram", () => {
    assert.deepEqual(tokenize("表"), ["表"]);
  });

  it("tokenizes the latin and CJK runs of one string separately", () => {
    assert.deepEqual(tokenize("查询SQL语句"), ["sql", "查询", "语句"]);
  });
});

describe("tokenizeContent", () => {
  it("drops English stopwords", () => {
    assert.deepEqual(tokenizeContent("send an email to a recipient"), [
      "send",
      "email",
      "recipient",
    ]);
  });

  it("keeps every CJK bigram, which no stopword list covers", () => {
    assert.deepEqual(tokenizeContent("给钉钉群发消息"), [
      "给钉",
      "钉钉",
      "钉群",
      "群发",
      "发消",
      "消息",
    ]);
  });
});

describe("SparseSpace", () => {
  const corpus = [
    "send an email message to a recipient with a subject",
    "search chat messages by keyword and channel",
    "get the current weather and forecast for a city",
  ];

  it("learns the vocabulary from the corpus and skips stopwords", () => {
    const space = new SparseSpace();
    space.fitTransform(corpus);
    assert.ok(space.vocab.has("email"));
    assert.ok(space.vocab.has("weather"));
    assert.ok(!space.vocab.has("to"));
  });

  it("emits one L2-normalized vector per text, in the order given", () => {
    const space = new SparseSpace();
    const vectors = space.fitTransform(corpus);
    assert.equal(vectors.length, corpus.length);
    for (const vector of vectors) {
      assert.ok(Object.keys(vector).length > 0);
      assert.ok(Math.abs(squaredNorm(vector) - 1) < 1e-9);
    }
  });

  it("returns an empty vector for a query that is entirely out of vocabulary", () => {
    const space = new SparseSpace();
    space.fitTransform(corpus);
    assert.deepEqual(space.transform("zzz qqq"), {});
  });

  it("weights a rare term above a term every document contains", () => {
    const space = new SparseSpace();
    space.fitTransform(["common rare", "common alpha", "common beta"]);
    const vector = space.transform("common rare");
    const commonWeight = vector[space.vocab.get("common")!];
    const rareWeight = vector[space.vocab.get("rare")!];
    assert.ok(rareWeight > commonWeight, `rare ${rareWeight} should exceed common ${commonWeight}`);
  });

  it("round-trips through JSON without changing a query vector", () => {
    const space = new SparseSpace();
    space.fitTransform(corpus);
    const expected = space.transform("weather forecast");
    const restored = SparseSpace.fromJSON(
      JSON.parse(JSON.stringify(space.toJSON())) as SparseSpaceJSON,
    );
    assert.deepEqual(restored.transform("weather forecast"), expected);
    assert.deepEqual([...restored.vocab.entries()], [...space.vocab.entries()]);
  });

  it("replaces the vocabulary statistics when fitted again", () => {
    const space = new SparseSpace();
    space.fitTransform(corpus);
    assert.ok(space.vocab.has("email"));
    assert.deepEqual(space.transform("totally unrelated"), {});

    space.fitTransform(["totally unrelated"]);
    assert.ok(space.vocab.has("totally"));
    assert.ok(Object.keys(space.transform("totally unrelated")).length > 0);
  });

  it("indexes a fresh term at the end of the vocabulary, so ids stay stable", () => {
    const space = new SparseSpace();
    space.fitTransform(["alpha beta"]);
    const before = space.vocab.size;
    space.fitTransform(["alpha beta gamma"]);
    assert.equal(space.vocab.get("gamma"), before);
  });
});
