import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  fuseLists,
  fuseScores,
  normalizeScores,
  rrfLists,
  rrfScores,
  RRF_K,
  type SearchHit,
} from "../../src/fusion.ts";

const hits = (...scores: Array<[string, number]>): SearchHit[] =>
  scores.map(([id, score]) => ({ id, score }));

describe("normalizeScores", () => {
  it("maps an empty channel to an empty result", () => {
    assert.equal(normalizeScores([]).size, 0);
  });

  it("maps the best hit to 1 and the worst to 0", () => {
    const normalized = normalizeScores(hits(["a", 9], ["b", 5], ["c", 1]));
    assert.equal(normalized.get("a"), 1);
    assert.equal(normalized.get("b"), 0.5);
    assert.equal(normalized.get("c"), 0);
  });

  it("is scale and sign independent", () => {
    const normalized = normalizeScores(hits(["a", -20], ["b", -10]));
    assert.equal(normalized.get("a"), 0);
    assert.equal(normalized.get("b"), 1);
  });

  it("gives a flat channel no weight at all", () => {
    const normalized = normalizeScores(hits(["a", 3], ["b", 3], ["c", 3]));
    assert.deepEqual([...normalized.values()], [0, 0, 0]);
  });

  it("scores a lone hit 0 rather than inventing evidence", () => {
    assert.equal(normalizeScores(hits(["only", 42])).get("only"), 0);
  });
});

describe("fuseScores", () => {
  it("returns the union of both channels", () => {
    const fused = fuseScores(hits(["a", 2], ["b", 1]), hits(["b", 2], ["c", 1]), 0.5, 0.5);
    assert.deepEqual(fused.map((match) => match.name).sort(), ["a", "b", "c"]);
  });

  it("counts a hit missing from one channel as 0 there", () => {
    const dense = hits(["a", 10], ["b", 0]);
    const sparse = hits(["b", 10], ["c", 0]);
    const fused = fuseScores(dense, sparse, 0.5, 0.5);
    const byName = new Map(fused.map((match) => [match.name, match.score]));
    assert.equal(fused.length, 3, "every id from either channel is scored");
    assert.equal(byName.get("a"), 0.5, "dense best, absent from sparse");
    assert.equal(byName.get("b"), 0.5, "sparse best, worst in dense");
    assert.equal(byName.get("c"), 0, "sparse worst, absent from dense");
  });

  it("applies the weights it is given", () => {
    const dense = hits(["a", 2], ["b", 1]);
    const sparse = hits(["b", 2], ["a", 1]);
    const denseOnly = fuseScores(dense, sparse, 1, 0);
    assert.deepEqual(
      denseOnly.map((match) => match.name),
      ["a", "b"],
    );
    const sparseOnly = fuseScores(dense, sparse, 0, 1);
    assert.deepEqual(
      sparseOnly.map((match) => match.name),
      ["b", "a"],
    );
    const balanced = fuseScores(dense, sparse, 0.5, 0.5);
    assert.equal(balanced[0].score, balanced[1].score);
  });

  it("lets the stronger channel break a tie", () => {
    const fused = fuseScores(hits(["a", 2], ["b", 1]), hits(["b", 2], ["a", 1]), 0.7, 0.3);
    assert.deepEqual(
      fused.map((match) => match.name),
      ["a", "b"],
    );
    assert.ok(fused[0].score > fused[1].score);
  });

  it("sorts best first and never truncates", () => {
    const fused = fuseScores(
      hits(["a", 1], ["b", 2], ["c", 3], ["d", 4]),
      hits(["d", 1], ["c", 2], ["b", 3], ["a", 4]),
      0.5,
      0.5,
    );
    assert.equal(fused.length, 4);
    const scores = fused.map((match) => match.score);
    assert.deepEqual(
      scores,
      [...scores].sort((left, right) => right - left),
    );
  });

  it("returns nothing when both channels are empty", () => {
    assert.deepEqual(fuseScores([], [], 0.5, 0.5), []);
  });
});

describe("rrfScores", () => {
  it("returns the union of both channels", () => {
    const fused = rrfScores(hits(["a", 2], ["b", 1]), hits(["b", 2], ["c", 1]));
    assert.deepEqual(fused.map((match) => match.name).sort(), ["a", "b", "c"]);
  });

  it("reads rank, not score magnitude", () => {
    // A channel whose scores span a huge range must not outrank one that does
    // not: with the same orders, both channels contribute the same shape.
    const wide = rrfScores(hits(["a", 1e6], ["b", 1]), hits(["b", 0.002], ["a", 0.001]));
    const narrow = rrfScores(hits(["a", 2], ["b", 1]), hits(["b", 2], ["a", 1]));
    assert.deepEqual(
      wide.map((match) => match.name),
      narrow.map((match) => match.name),
    );
    assert.equal(wide[0].score, wide[1].score, "symmetric ranks are a tie");
  });

  it("prefers an id that both channels rank over a lone rank 1", () => {
    const fused = rrfScores(
      hits(["only_dense", 9], ["both", 1]),
      hits(["both", 9], ["only_lex", 1]),
    );
    assert.equal(fused[0].name, "both");
    assert.ok(fused[0].score > fused[1].score);
  });

  it("uses 1/(k+rank) with a 1-based rank", () => {
    const fused = rrfScores(hits(["a", 1]), []);
    assert.equal(fused[0].score, 1 / (RRF_K + 1));
    const small = rrfScores(hits(["a", 1]), [], 10);
    assert.equal(small[0].score, 1 / 11);
  });

  it("drops a channel whose weight is zero", () => {
    const dense = hits(["a", 2], ["b", 1]);
    const lexical = hits(["b", 2], ["a", 1]);
    assert.deepEqual(
      rrfScores(dense, lexical, RRF_K, 1, 0).map((match) => match.name),
      ["a", "b"],
    );
    assert.deepEqual(
      rrfScores(dense, lexical, RRF_K, 0, 1).map((match) => match.name),
      ["b", "a"],
    );
  });

  it("returns nothing when both channels are empty", () => {
    assert.deepEqual(rrfScores([], []), []);
  });
});

describe("fuseLists", () => {
  const channel = (weight: number, ...ids: string[]): { hits: SearchHit[]; weight: number } => ({
    hits: ids.map((id, index) => ({ id, score: ids.length - index })),
    weight,
  });

  it("agrees with fuseScores on two channels", () => {
    const dense = hits(["a", 2], ["b", 1]);
    const sparse = hits(["b", 2], ["c", 1]);
    assert.deepEqual(
      fuseLists([
        { hits: dense, weight: 0.5 },
        { hits: sparse, weight: 0.5 },
      ]),
      fuseScores(dense, sparse, 0.5, 0.5),
    );
  });

  it("lets a tool both dense views rank beat one that only one ranks first", () => {
    // The shipped split: 0.20 full, 0.40 property names, 0.40 lexical.
    const fused = fuseLists([
      channel(0.2, "both", "dense_only"),
      channel(0.4, "both", "name_only"),
      channel(0.4, "lexical_only"),
    ]);
    assert.equal(fused[0].name, "both", "two second-place ranks beat isolated firsts");
  });

  it("renormalizes over the channels that returned hits", () => {
    const fused = fuseLists([
      channel(0.2, "dense_top", "dense_second"),
      channel(0.4),
      channel(0.4, "lex_top", "lex_second"),
    ]);
    const byName = new Map(fused.map((match) => [match.name, match.score]));
    assert.equal(byName.get("lex_top"), 2 / 3, "0.40 of a live 0.60");
    assert.equal(byName.get("dense_top"), 1 / 3, "0.20 of a live 0.60");
    assert.equal(
      fused.reduce((sum, match) => sum + match.score, 0),
      1,
      "weights sum to 1",
    );
  });

  it("returns the single live channel at full weight rather than at its nominal one", () => {
    const fused = fuseLists([channel(0.2, "a", "b"), channel(0.4), channel(0.4)]);
    assert.deepEqual(
      fused.map((match) => match.name),
      ["a", "b"],
    );
    assert.equal(fused[0].score, 1);
    assert.equal(fused[1].score, 0);
  });

  it("drops a channel whose weight is zero", () => {
    const fused = fuseLists([channel(1, "a", "b"), channel(0, "b", "a")]);
    assert.deepEqual(
      fused.map((match) => match.name),
      ["a", "b"],
    );
  });

  it("returns nothing when every channel is empty", () => {
    assert.deepEqual(fuseLists([channel(0.2), channel(0.4), channel(0.4)]), []);
    assert.deepEqual(fuseLists([]), []);
  });
});

describe("rrfLists", () => {
  it("agrees with rrfScores on two channels", () => {
    const dense = hits(["a", 2], ["b", 1]);
    const lexical = hits(["b", 2], ["a", 1]);
    assert.deepEqual(
      rrfLists([
        { hits: dense, weight: 1 },
        { hits: lexical, weight: 1 },
      ]),
      rrfScores(dense, lexical),
    );
  });

  it("sums 1/(k+rank) across any number of channels", () => {
    const fused = rrfLists(
      [
        { hits: hits(["a", 1]), weight: 1 },
        { hits: hits(["a", 1]), weight: 1 },
        { hits: hits(["a", 1]), weight: 1 },
      ],
      RRF_K,
    );
    assert.equal(fused[0].score, 3 / (RRF_K + 1));
  });

  it("scales each channel's contribution by its weight", () => {
    const fused = rrfLists([
      { hits: hits(["a", 1]), weight: 0.2 },
      { hits: hits(["b", 1]), weight: 0.8 },
    ]);
    assert.equal(fused[0].name, "b");
    assert.equal(fused[0].score, 0.8 / (RRF_K + 1));
  });
});
