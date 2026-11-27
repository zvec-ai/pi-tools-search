import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { bm25Rank } from "../../src/bm25.ts";
import { FIXTURE_TOOLS } from "../fixtures/tools.ts";

describe("bm25Rank", () => {
  it("ranks the document that shares the query terms first", () => {
    const matches = bm25Rank("execute a read-only sql query", FIXTURE_TOOLS, 3);
    assert.equal(matches[0].name, "run_sql");
  });

  it("matches a Chinese query through CJK bigrams", () => {
    // No ASCII in the query, so character bigrams are the only path into a
    // tool whose description is English.
    const matches = bm25Rank("给钉钉群发消息", FIXTURE_TOOLS, 3);
    assert.equal(matches[0].name, "send_dingtalk_message");
  });

  it("scores strictly positive and sorts descending", () => {
    const matches = bm25Rank("github repository issue", FIXTURE_TOOLS, 5);
    assert.ok(matches.length > 1);
    for (const match of matches) assert.ok(match.score > 0);
    const scores = matches.map((match) => match.score);
    assert.deepEqual(
      scores,
      [...scores].sort((a, b) => b - a),
    );
  });

  it("honours the limit", () => {
    assert.equal(bm25Rank("send a message", FIXTURE_TOOLS, 2).length, 2);
    assert.equal(bm25Rank("send a message", FIXTURE_TOOLS, 1).length, 1);
  });

  it("returns nothing for an empty or stopword-only query", () => {
    assert.deepEqual(bm25Rank("", FIXTURE_TOOLS, 5), []);
    assert.deepEqual(bm25Rank("   ", FIXTURE_TOOLS, 5), []);
    assert.deepEqual(bm25Rank("please can you do the", FIXTURE_TOOLS, 5), []);
  });

  it("returns nothing when no document shares a query term", () => {
    assert.deepEqual(bm25Rank("zzz qqq xyz", FIXTURE_TOOLS, 5), []);
  });

  it("returns nothing for an empty corpus or a non-positive limit", () => {
    assert.deepEqual(bm25Rank("send email", [], 5), []);
    assert.deepEqual(bm25Rank("send email", FIXTURE_TOOLS, 0), []);
  });

  it("counts a query term once however often it repeats", () => {
    const once = bm25Rank("send email", FIXTURE_TOOLS, 5);
    const repeated = bm25Rank("send send send email email", FIXTURE_TOOLS, 5);
    assert.deepEqual(
      repeated.map((match) => match.name),
      once.map((match) => match.name),
    );
  });
});
