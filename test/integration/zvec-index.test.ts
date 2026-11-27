/**
 * Drives a real zvec collection end to end — create, batch insert, dense query,
 * full-text (BM25) query, fusion, persist, reopen, degrade — with the
 * deterministic fixture embedder, so no model weights are downloaded.
 */
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, describe, it } from "node:test";
import { ZvecToolIndex, describeFts } from "../../src/zvec-index.ts";
import { corpusSignature, type ToolDocument } from "../../src/signature.ts";
import {
  FIXTURE_DIM,
  FIXTURE_MODEL_ID,
  FIXTURE_QUERIES,
  FIXTURE_TOOLS,
  FIXTURE_TOOLS_WITH_NAMES,
  createHashEmbedder,
} from "../fixtures/tools.ts";

const embedFn = createHashEmbedder();
const options = { embedFn, modelId: FIXTURE_MODEL_ID };

const root = mkdtempSync(join(tmpdir(), "pi-tools-search-test-"));
const store = (name: string) => ({
  dbDir: join(root, name),
  metaPath: join(root, `${name}.meta.json`),
});

after(() => {
  rmSync(root, { recursive: true, force: true });
});

interface MetaFile {
  signature: string;
  dim: number;
}

describe("ZvecToolIndex.openOrBuild", () => {
  const { dbDir, metaPath } = store("build");
  let index!: ZvecToolIndex;

  before(async () => {
    index = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dbDir, metaPath, options);
  });
  after(() => index.close());

  it("builds a native collection rather than degrading", () => {
    assert.equal(index.isFallback, false);
    assert.equal(index.origin, "built");
    assert.equal(index.documents.length, FIXTURE_TOOLS.length);
    assert.ok(index.buildMs >= 0);
  });

  it("persists the corpus signature and the dimension next to the store", () => {
    assert.ok(existsSync(dbDir));
    assert.ok(existsSync(metaPath));
    const meta = JSON.parse(readFileSync(metaPath, "utf8")) as MetaFile;
    // zvec keeps the BM25 statistics inside the segment now, so the metadata
    // file carries no vocabulary and no IDF table.
    assert.deepEqual(Object.keys(meta).sort(), ["dim", "signature"]);
    assert.equal(meta.signature, corpusSignature(FIXTURE_TOOLS, FIXTURE_MODEL_ID, describeFts()));
    assert.equal(meta.dim, FIXTURE_DIM);
  });

  it("finds the right tool for every fixture query, in both languages", async () => {
    for (const { query, expected } of FIXTURE_QUERIES) {
      const ranked = await index.search(query, 3);
      assert.equal(ranked[0]?.name, expected, `top hit for "${query}"`);
      assert.ok(ranked.length <= 3);
      assert.ok(ranked.every((match) => match.score >= 0));
    }
  });

  it("serves a dense-only query when the full-text index matches nothing", async () => {
    const matches = await index.search("zzz qqq xyz", 4);
    assert.equal(matches.length, 4);
    const ids = new Set(FIXTURE_TOOLS.map((doc) => doc.id));
    assert.ok(matches.every((match) => ids.has(match.name)));
  });

  it("returns dense hits from searchDense", async () => {
    const hits = await index.searchDense("send an email message", 3);
    assert.equal(hits.length, 3);
    assert.equal(hits[0].id, "send_email");
    for (const hit of hits) assert.equal(typeof hit.score, "number");
  });

  it("returns full-text hits from searchLexical without touching the embeddings", async () => {
    const hits = await index.searchLexical("send an email message to a recipient", 4);
    assert.ok(hits.length > 0);
    assert.ok(
      hits.some((hit) => hit.id === "send_email"),
      "the email tool is somewhere in the full-text window",
    );
    for (const hit of hits) assert.ok(hit.score > 0);
    // A query the tokenizer keeps nothing of matches no document: the ablation
    // reports the channel honestly instead of borrowing dense hits.
    assert.deepEqual(await index.searchLexical("zzz qqq xyz", 4), []);
  });

  it("fuses the same candidate lists with RRF when asked", async () => {
    const query = "send an email message to a recipient";
    const weighted = await index.search(query, 5);
    const rrf = await index.searchWith(query, 5, { fusion: "rrf" });
    assert.equal(rrf.length, weighted.length);
    assert.equal(rrf[0]?.name, "send_email");
    // RRF scores live on a different scale (1/(k+rank)), so only the order is
    // comparable with the weighted sum — and the two do disagree at the tail,
    // which is exactly what the benchmark measures.
    const rrfIds = new Set(rrf.map((match) => match.name));
    const shared = weighted.filter((match) => rrfIds.has(match.name)).length;
    assert.ok(shared >= 3, `only ${shared} of ${rrf.length} candidates agree`);
    assert.ok(rrf.every((match) => match.score > 0 && match.score < 1));
  });

  it("caches the query embedding, so a repeat query costs no second embed", async () => {
    let calls = 0;
    const counting = createHashEmbedder();
    const counted: typeof embedFn = async (texts) => {
      calls += 1;
      return counting(texts);
    };
    const { dbDir: countedDir, metaPath: countedMeta } = store("counted");
    const countedIndex = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, countedDir, countedMeta, {
      embedFn: counted,
      modelId: FIXTURE_MODEL_ID,
    });
    try {
      const buildCalls = calls;
      assert.ok(buildCalls >= 1, "building embeds the corpus once");
      await countedIndex.search("send an email message", 3);
      const afterFirst = calls;
      await countedIndex.search("send an email message", 3);
      assert.equal(calls, afterFirst, "the second identical query reuses the cached vector");
      await countedIndex.search("search chat messages", 3);
      assert.equal(calls, afterFirst + 1, "a different query embeds again");
    } finally {
      countedIndex.close();
    }
  });

  it("inserts a corpus larger than one write batch", async () => {
    // zvec caps a single write; the index chunks it. 600 > the 512 batch size.
    const many: ToolDocument[] = Array.from({ length: 600 }, (_, i) => ({
      id: `tool_${String(i).padStart(4, "0")}`,
      text: `tool_${i} generated fixture tool number ${i} doing task ${i % 17}`,
    }));
    const { dbDir: bigDir, metaPath: bigMeta } = store("large");
    const big = await ZvecToolIndex.openOrBuild(many, bigDir, bigMeta, options);
    try {
      assert.equal(big.isFallback, false);
      assert.equal(big.documents.length, 600);
      const matches = await big.search("generated fixture tool number 599", 5);
      assert.ok(matches.length > 0);
      assert.ok(matches.some((match) => match.name === "tool_0599"));
    } finally {
      big.close();
    }
  });
});

describe("ZvecToolIndex cache reuse", () => {
  const { dbDir, metaPath } = store("cached");

  it("opens the persisted store when the corpus signature matches", async () => {
    const first = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dbDir, metaPath, options);
    const expected = await first.search("send an email message to a recipient", 5);
    first.close();

    const second = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dbDir, metaPath, options);
    try {
      assert.equal(second.origin, "cached");
      assert.equal(second.isFallback, false);
      assert.deepEqual(await second.search("send an email message to a recipient", 5), expected);
    } finally {
      second.close();
    }
  });

  it("rebuilds in place when the corpus changed", async () => {
    const changed = [...FIXTURE_TOOLS, { id: "ping", text: "ping ping Ping the service" }];
    const rebuilt = await ZvecToolIndex.openOrBuild(changed, dbDir, metaPath, options);
    try {
      assert.equal(rebuilt.origin, "built");
      assert.equal(rebuilt.documents.length, changed.length);
      const meta = JSON.parse(readFileSync(metaPath, "utf8")) as MetaFile;
      assert.equal(meta.signature, corpusSignature(changed, FIXTURE_MODEL_ID, describeFts()));
      assert.ok(
        (await rebuilt.search("ping the service", 3)).some((match) => match.name === "ping"),
      );
    } finally {
      rebuilt.close();
    }
  });

  it("rebuilds when the model id changed, even with the same corpus", async () => {
    const otherModel = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dbDir, metaPath, {
      embedFn,
      modelId: "test/another-embedder",
    });
    try {
      assert.equal(otherModel.origin, "built");
    } finally {
      otherModel.close();
    }
  });

  it("rebuilds when the persisted metadata is unreadable", async () => {
    const { dbDir: dir, metaPath: meta } = store("corrupt");
    const built = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dir, meta, options);
    built.close();

    writeFileSync(meta, "{ not json");
    const corrupt = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dir, meta, options);
    corrupt.close();
    assert.equal(corrupt.origin, "built");

    rmSync(meta);
    const missing = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dir, meta, options);
    missing.close();
    assert.equal(missing.origin, "built");
  });
});

describe("ZvecToolIndex with a different FTS tokenizer", () => {
  // `standard` keeps `send_email` as one token, so the infix "mail" matches
  // nothing; the ngram tokenizer shreds it into 3-character pieces and does.
  // That difference is the whole question behind the tokenizer ablation.
  const NGRAM = { tokenizer: "ngram", extra: { ngram_min: 3, ngram_max: 3 } };

  it("indexes the same corpus into a different token stream", async () => {
    const plain = await ZvecToolIndex.openOrBuild(
      FIXTURE_TOOLS,
      store("tok-standard").dbDir,
      store("tok-standard").metaPath,
      options,
    );
    const ngram = await ZvecToolIndex.openOrBuild(
      FIXTURE_TOOLS,
      store("tok-ngram").dbDir,
      store("tok-ngram").metaPath,
      { ...options, fts: NGRAM },
    );
    try {
      assert.deepEqual(await plain.searchLexical("mail", 4), []);
      const hits = await ngram.searchLexical("mail", 4);
      assert.ok(
        hits.some((hit) => hit.id === "send_email"),
        `ngram should match send_email for "mail", got ${hits.map((hit) => hit.id).join(",")}`,
      );
      // A word the standard tokenizer whole-tokenizes still works under ngram.
      assert.ok((await ngram.searchLexical("weather", 4)).some((hit) => hit.id === "get_weather"));
    } finally {
      plain.close();
      ngram.close();
    }
  });

  it("does not reopen a store built with another tokenizer", async () => {
    const { dbDir, metaPath } = store("tok-reuse");
    const first = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dbDir, metaPath, options);
    first.close();
    const withNgram = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dbDir, metaPath, {
      ...options,
      fts: NGRAM,
    });
    try {
      assert.equal(withNgram.origin, "built", "a tokenizer change invalidates the cache");
      const meta = JSON.parse(readFileSync(metaPath, "utf8")) as MetaFile;
      assert.equal(
        meta.signature,
        corpusSignature(FIXTURE_TOOLS, FIXTURE_MODEL_ID, describeFts(NGRAM)),
      );
    } finally {
      withNgram.close();
    }
  });
});

describe("ZvecToolIndex with a document prefix", () => {
  // EmbeddingGemma wants `title: none | text: ` on every document. The prefix
  // changes every vector but not the corpus hash, so it has to enter the store
  // key by hand — and a store built with it must not be reopened without one.
  const PREFIX = "title: none | text: ";

  it("embeds with the prefix and keys the store on it", async () => {
    const { dbDir, metaPath } = store("doc-prefix");
    const embedded: string[] = [];
    const recording = async (texts: readonly string[]) => {
      embedded.push(...texts);
      return embedFn(texts);
    };

    const prefixed = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dbDir, metaPath, {
      ...options,
      embedFn: recording,
      docPrefix: PREFIX,
    });
    try {
      assert.ok(embedded.length > 0);
      assert.ok(
        embedded.every((text) => text.startsWith(PREFIX)),
        "every dense input carries the document prefix",
      );
      const meta = JSON.parse(readFileSync(metaPath, "utf8")) as MetaFile;
      assert.equal(
        meta.signature,
        corpusSignature(FIXTURE_TOOLS, FIXTURE_MODEL_ID, `${describeFts()}|doc:${PREFIX}`),
      );
    } finally {
      prefixed.close();
    }

    const plain = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dbDir, metaPath, options);
    try {
      assert.equal(plain.origin, "built", "a dropped prefix invalidates the cache");
    } finally {
      plain.close();
    }
  });

  it("keeps the full-text side unprefixed", async () => {
    // The prefix belongs to the dense channel only: a BM25 index that stores
    // `title: none | text:` five hundred times is noise, and Qwen-style query
    // instructions would be searchable words. Asserted on the document text the
    // index keeps for the lexical side, not on a ranking — the fixture embedder
    // has no semantics to rank with.
    const { dbDir, metaPath } = store("doc-prefix-fts");
    const index = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dbDir, metaPath, {
      ...options,
      docPrefix: PREFIX,
    });
    try {
      for (const document of index.documents) {
        assert.ok(!document.text.startsWith(PREFIX), `${document.id} keeps its own text`);
      }
    } finally {
      index.close();
    }
  });
});

describe("ZvecToolIndex degradation", () => {
  it("falls back to BM25 when embedding fails, and still answers", async () => {
    const { dbDir, metaPath } = store("fallback");
    const broken = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dbDir, metaPath, {
      embedFn: async () => {
        throw new Error("model unavailable");
      },
      modelId: FIXTURE_MODEL_ID,
    });
    try {
      assert.equal(broken.isFallback, true);
      assert.equal(broken.origin, "fallback");
      assert.equal(broken.fallbackReason, "embed", "the callers can tell which half failed");
      const matches = await broken.search("execute a read-only sql query", 3);
      assert.equal(matches[0]?.name, "run_sql");
      assert.deepEqual(await broken.searchDense("anything", 3), []);
      assert.deepEqual(await broken.searchLexical("anything", 3), []);
    } finally {
      broken.close();
    }
  });

  it("falls back to BM25 when a query-time embedding fails", async () => {
    const { dbDir, metaPath } = store("query-failure");
    let failNext = false;
    const flaky = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dbDir, metaPath, {
      embedFn: async (texts) => {
        if (failNext) throw new Error("transient inference failure");
        return embedFn(texts);
      },
      modelId: FIXTURE_MODEL_ID,
    });
    try {
      assert.equal(flaky.isFallback, false);
      failNext = true;
      const matches = await flaky.search("execute a read-only sql query", 3);
      assert.equal(matches[0]?.name, "run_sql", "a failed query degrades, it does not throw");
    } finally {
      flaky.close();
    }
  });

  it("records the query instruction and the weights on the store", async () => {
    const { dbDir, metaPath } = store("prefixed");
    const seen: string[][] = [];
    const index = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dbDir, metaPath, {
      embedFn: async (texts) => {
        seen.push([...texts]);
        return embedFn(texts);
      },
      modelId: FIXTURE_MODEL_ID,
      queryPrefix: "Instruct: pick a tool\nQuery: ",
      weights: { dense: 0.7, name: 0.15, lexical: 0.15 },
    });
    try {
      assert.deepEqual(index.weights, { dense: 0.7, name: 0.15, lexical: 0.15 });
      assert.equal(index.queryPrefix, "Instruct: pick a tool\nQuery: ");
      assert.equal(index.modelId, FIXTURE_MODEL_ID);
      seen.length = 0;
      await index.search("execute a read-only sql query", 3);
      assert.equal(seen.length, 1, "one embedding for both dense fields");
      assert.equal(seen[0][0], "Instruct: pick a tool\nQuery: execute a read-only sql query");
    } finally {
      index.close();
    }
  });

  it("keeps close idempotent and answers from BM25 afterwards", async () => {
    const { dbDir, metaPath } = store("closed");
    const index = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, dbDir, metaPath, options);
    index.close();
    index.close();
    assert.equal(index.isFallback, true);
    const matches = await index.search("archive a chat conversation", 3);
    assert.equal(matches[0]?.name, "archive_conversation");
  });
});

describe("ZvecToolIndex with the second dense view", () => {
  const { dbDir, metaPath } = store("names");
  let index!: ZvecToolIndex;

  before(async () => {
    index = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS_WITH_NAMES, dbDir, metaPath, options);
  });
  after(() => index.close());

  it("adds a vector field to the existing collection, not a second store", () => {
    assert.equal(index.isFallback, false);
    assert.equal(index.origin, "built");
    assert.equal(index.hasNameField, true);
    assert.equal(index.documents.length, FIXTURE_TOOLS.length);
  });

  it("still answers every fixture query from the fused ranking", async () => {
    for (const { query, expected } of FIXTURE_QUERIES) {
      const ranked = await index.search(query, 3);
      assert.equal(ranked[0]?.name, expected, `top hit for "${query}"`);
    }
  });

  it("ranks the property-name view on its own", async () => {
    const hits = await index.searchNames("send an email message", 5);
    assert.equal(hits.length, 5);
    assert.equal(hits[0].id, "send_email");
  });

  it("feeds that view into the fusion as a real channel", async () => {
    // Name 1.0 and nothing else: the fused order must be the field's own order.
    const fused = await index.searchWith("send an email message", 5, {
      denseWeight: 0,
      nameWeight: 1,
      lexicalWeight: 0,
    });
    const alone = await index.searchNames("send an email message", 5);
    assert.deepEqual(
      fused.map((match) => match.name),
      alone.map((hit) => hit.id),
    );
  });

  it("serves a dense-only query from both views when the full-text index matches nothing", async () => {
    const matches = await index.search("zzz qqq xyz", 4);
    const ids = new Set(FIXTURE_TOOLS.map((doc) => doc.id));
    assert.equal(matches.length, 4);
    assert.ok(matches.every((match) => ids.has(match.name)));
  });

  it("leaves a store without the field exactly as it was", async () => {
    const { dbDir: plainDir, metaPath: plainMeta } = store("names-absent");
    const plain = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, plainDir, plainMeta, options);
    try {
      assert.equal(plain.hasNameField, false);
      assert.deepEqual(await plain.searchNames("send an email message", 3), []);
      assert.equal((await plain.search("send an email message", 3))[0]?.name, "send_email");
    } finally {
      plain.close();
    }
  });

  it("reuses the store only while both views match, and drops the field on removal", async () => {
    const { dbDir: reuseDir, metaPath: reuseMeta } = store("names-reuse");
    const first = await ZvecToolIndex.openOrBuild(
      FIXTURE_TOOLS_WITH_NAMES,
      reuseDir,
      reuseMeta,
      options,
    );
    const expected = await first.search("send an email message", 5);
    first.close();

    const cached = await ZvecToolIndex.openOrBuild(
      FIXTURE_TOOLS_WITH_NAMES,
      reuseDir,
      reuseMeta,
      options,
    );
    try {
      assert.equal(cached.origin, "cached", "a two-field store reopens cleanly");
      assert.equal(cached.hasNameField, true);
      assert.deepEqual(await cached.search("send an email message", 5), expected);
    } finally {
      cached.close();
    }

    const edited = FIXTURE_TOOLS_WITH_NAMES.map((doc, position) =>
      position === 0 ? { ...doc, names: `${doc.names ?? ""} extra` } : doc,
    );
    const rebuilt = await ZvecToolIndex.openOrBuild(edited, reuseDir, reuseMeta, options);
    rebuilt.close();
    assert.equal(rebuilt.origin, "built", "a changed view invalidates the cache");

    const removed = await ZvecToolIndex.openOrBuild(FIXTURE_TOOLS, reuseDir, reuseMeta, options);
    try {
      assert.equal(removed.origin, "built");
      assert.equal(removed.hasNameField, false);
      assert.deepEqual(await removed.searchNames("send an email message", 3), []);
    } finally {
      removed.close();
    }
  });

  it("falls back to BM25 without losing the corpus", async () => {
    const { dbDir: brokenDir, metaPath: brokenMeta } = store("names-fallback");
    const broken = await ZvecToolIndex.openOrBuild(
      FIXTURE_TOOLS_WITH_NAMES,
      brokenDir,
      brokenMeta,
      {
        embedFn: async () => {
          throw new Error("model unavailable");
        },
        modelId: FIXTURE_MODEL_ID,
      },
    );
    try {
      assert.equal(broken.isFallback, true);
      const matches = await broken.search("execute a read-only sql query", 3);
      assert.equal(matches[0]?.name, "run_sql");
    } finally {
      broken.close();
    }
  });
});
