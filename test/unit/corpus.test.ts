import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { ToolInfo } from "@earendil-works/pi-coding-agent";
import { createCorpusMemo, isSearchable, searchableDocuments } from "../../src/corpus.ts";

/** A registry entry as Pi reports it; only the fields the corpus reads matter. */
function info(name: string, overrides: Partial<ToolInfo> = {}): ToolInfo {
  return {
    name,
    description: `Stub tool ${name}`,
    exposure: "deferred",
    sourceInfo: { path: `stub:${name}`, source: "stub", scope: "temporary", origin: "top-level" },
    ...overrides,
  } as ToolInfo;
}

const SCHEMA = {
  type: "object",
  properties: { to: { type: "string", description: "Recipient address" } },
};

/**
 * Shared, not inlined: `getAllTools()` copies `parameters` and `namespace` by
 * reference, so a fixture that rebuilt either on every call would report a
 * corpus change where Pi reports none.
 */
const NAMESPACE = { name: "ns", description: "Namespace" };

/**
 * The registry the way Pi hands it over: `getAllTools()` maps its definition
 * store into a fresh array of fresh objects on every call, so no two reports
 * share an array or a wrapper — only the schema and namespace objects inside.
 */
function registry(): ToolInfo[] {
  return [
    info("send_email", { description: "Send mail", parameters: SCHEMA }),
    info("read", { exposure: "direct" }),
    info("ns__run_sql", {
      description: "Execute a query",
      exposure: "codemode",
      namespace: NAMESPACE,
    }),
  ];
}

describe("isSearchable", () => {
  it("takes the codemode and deferred exposures and leaves the declared ones out", () => {
    assert.equal(isSearchable("deferred"), true);
    assert.equal(isSearchable("codemode"), true);
    assert.equal(isSearchable("direct"), false);
    assert.equal(isSearchable("model-only"), false);
  });
});

describe("searchableDocuments", () => {
  it("keeps the searchable tools and drops the declared ones", () => {
    assert.deepEqual(
      searchableDocuments(registry(), false).map((doc) => doc.id),
      ["send_email", "ns__run_sql"],
    );
  });

  it("builds both dense views by default", () => {
    const [doc] = searchableDocuments(registry(), true);
    assert.equal(doc?.text, "send_email send email Send mail to Recipient address");
    assert.equal(doc?.names, "send_email send email Send mail to");
  });

  it("leaves the second view out when it is switched off", () => {
    const [doc] = searchableDocuments(registry(), false);
    assert.equal(doc?.names, undefined);
  });

  it("carries the namespace into both views", () => {
    const [, doc] = searchableDocuments(registry(), true);
    assert.match(doc?.text ?? "", /ns Namespace$/);
    assert.match(doc?.names ?? "", /ns Namespace$/);
  });
});

describe("createCorpusMemo", () => {
  it("reuses one documents array across reports of an unchanged registry", () => {
    const corpus = createCorpusMemo(true);
    const first = corpus(registry());
    const second = corpus(registry());
    assert.equal(second.documents, first.documents);
    assert.deepEqual(second.documents, searchableDocuments(registry(), true));
  });

  it("re-selects the searchable subset every time, because the host may have loaded tools", () => {
    const corpus = createCorpusMemo(true);
    const first = corpus(registry());
    const second = corpus(registry());
    assert.notEqual(second.searchable, first.searchable);
    assert.deepEqual(
      second.searchable.map((tool) => tool.name),
      ["send_email", "ns__run_sql"],
    );
  });

  it("sees an edited description", () => {
    const corpus = createCorpusMemo(true);
    const before = corpus(registry());
    const after = corpus([
      info("send_email", { description: "Deliver a message", parameters: SCHEMA }),
      info("read", { exposure: "direct" }),
      info("ns__run_sql", {
        description: "Execute a query",
        exposure: "codemode",
        namespace: NAMESPACE,
      }),
    ]);
    assert.notEqual(after.documents, before.documents);
    assert.match(after.documents[0]?.text ?? "", /Deliver a message/);
  });

  it("sees a tool that joins the searchable set", () => {
    const corpus = createCorpusMemo(true);
    const before = corpus(registry());
    const after = corpus([...registry(), info("get_weather", { description: "Forecast" })]);
    assert.notEqual(after.documents, before.documents);
    assert.equal(after.documents.length, 3);
  });

  it("sees a tool that leaves the searchable set without leaving the registry", () => {
    const corpus = createCorpusMemo(true);
    const before = corpus(registry());
    const after = corpus([
      info("send_email", { description: "Send mail", parameters: SCHEMA }),
      info("read", { exposure: "direct" }),
      info("ns__run_sql", {
        description: "Execute a query",
        exposure: "direct",
        namespace: NAMESPACE,
      }),
    ]);
    assert.notEqual(after.documents, before.documents);
    assert.deepEqual(
      after.documents.map((doc) => doc.id),
      ["send_email"],
    );
  });

  it("sees a tool that is unregistered", () => {
    const corpus = createCorpusMemo(true);
    const before = corpus(registry());
    const after = corpus([info("send_email", { description: "Send mail", parameters: SCHEMA })]);
    assert.notEqual(after.documents, before.documents);
    assert.equal(after.documents.length, 1);
  });

  it("rebuilds for a re-registered schema, which is the safe side of an identity compare", () => {
    const corpus = createCorpusMemo(true);
    const before = corpus(registry());
    const after = corpus([
      info("send_email", { description: "Send mail", parameters: { ...SCHEMA } }),
      info("read", { exposure: "direct" }),
      info("ns__run_sql", {
        description: "Execute a query",
        exposure: "codemode",
        namespace: NAMESPACE,
      }),
    ]);
    assert.notEqual(after.documents, before.documents);
    assert.deepEqual(after.documents, before.documents);
  });

  it("keeps one memo per install, so two sessions cannot see each other's corpus", () => {
    const first = createCorpusMemo(true);
    const second = createCorpusMemo(true);
    assert.notEqual(second(registry()).documents, first(registry()).documents);
  });

  it("honours the name-view switch it was created with", () => {
    const corpus = createCorpusMemo(false);
    assert.equal(corpus(registry()).documents[0]?.names, undefined);
  });

  it("caches an empty corpus too", () => {
    const corpus = createCorpusMemo(true);
    const first = corpus([]);
    assert.deepEqual(first.searchable, []);
    assert.deepEqual(first.documents, []);
    assert.equal(corpus([]).documents, first.documents);
  });
});
