import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { buildDocument, buildNameDocument } from "../../src/document.ts";

describe("buildDocument", () => {
  it("emits the name, the name with underscores as spaces, and the description", () => {
    assert.equal(
      buildDocument({ name: "run_sql", description: "Execute a query" }),
      "run_sql run sql Execute a query",
    );
  });

  it("repeats a name that has no underscore, matching Pi byte for byte", () => {
    assert.equal(buildDocument({ name: "search" }), "search search");
  });

  it("drops an absent description without leaving a gap", () => {
    const text = buildDocument({ name: "web_search" });
    assert.equal(text, "web_search web search");
    assert.ok(!text.includes("  "));
  });

  it("walks the parameter schema: descriptions, then property names", () => {
    assert.equal(
      buildDocument({
        name: "send_email",
        description: "Send mail",
        parameters: {
          type: "object",
          description: "Arguments",
          properties: {
            to: { type: "string", description: "Recipient address" },
            cc: { type: "string" },
          },
        },
      }),
      "send_email send email Send mail Arguments to Recipient address cc",
    );
  });

  it("recurses into nested objects, array items, and schema variants", () => {
    const text = buildDocument({
      name: "nested",
      parameters: {
        type: "object",
        properties: {
          filter: {
            type: "object",
            description: "Filter options",
            properties: { since: { type: "string", description: "Start date" } },
          },
          paths: { type: "array", items: { type: "string", description: "File path" } },
        },
        anyOf: [{ description: "First variant" }],
        oneOf: [{ description: "Only variant" }],
      },
    });
    assert.ok(text.includes("Filter options"));
    assert.ok(text.includes("since Start date"));
    assert.ok(text.includes("File path"));
    assert.ok(text.includes("First variant"));
    assert.ok(text.includes("Only variant"));
  });

  it("appends the namespace name, description, and instructions", () => {
    assert.equal(
      buildDocument({
        name: "list_repos",
        description: "List repositories",
        namespace: {
          name: "mcp__github",
          description: "GitHub server",
          instructions: "Use for repository work",
        },
      }),
      "list_repos list repos List repositories mcp__github GitHub server Use for repository work",
    );
  });

  it("ignores a namespace whose fields are empty", () => {
    const text = buildDocument({
      name: "bare",
      description: "Bare tool",
      namespace: { name: "mcp__empty" },
    });
    assert.equal(text, "bare bare Bare tool mcp__empty");
  });

  it("accepts a tool with no parameters at all", () => {
    assert.equal(buildDocument({ name: "ping", description: "Ping" }), "ping ping Ping");
  });

  it("ignores a non-object parameters value instead of throwing", () => {
    assert.equal(
      buildDocument({ name: "odd", description: "Odd", parameters: "not a schema" }),
      "odd odd Odd",
    );
  });
});

describe("buildNameDocument", () => {
  it("keeps the header and namespace but drops every property description", () => {
    assert.equal(
      buildNameDocument({
        name: "send_email",
        description: "Send mail",
        parameters: {
          type: "object",
          description: "Arguments",
          properties: {
            to: { type: "string", description: "Recipient address" },
            cc: { type: "string" },
          },
        },
        namespace: { name: "mcp__mail", description: "Mail server", instructions: "Use for mail" },
      }),
      "send_email send email Send mail to cc mcp__mail Mail server Use for mail",
    );
  });

  it("keeps property names found through nested objects, items, and variants", () => {
    assert.equal(
      buildNameDocument({
        name: "nested",
        parameters: {
          type: "object",
          properties: {
            filter: {
              type: "object",
              description: "Filter options",
              properties: { since: { type: "string", description: "Start date" } },
            },
            paths: { type: "array", items: { properties: { path: {} } } },
          },
          anyOf: [{ description: "First variant", properties: { alt: {} } }],
        },
      }),
      "nested nested filter since paths path alt",
    );
  });

  it("collapses a property name that appears twice", () => {
    assert.equal(
      buildNameDocument({
        name: "dup",
        parameters: {
          properties: { target: { type: "string" } },
          anyOf: [{ properties: { target: { type: "number" } } }],
        },
      }),
      "dup dup target",
    );
  });

  it("equals the full document when there are no parameters to trim", () => {
    const tool = { name: "web_search", description: "Search the web" };
    assert.equal(buildNameDocument(tool), "web_search web search Search the web");
    assert.equal(buildNameDocument(tool), buildDocument(tool));
  });

  it("ignores a non-object parameters value instead of throwing", () => {
    assert.equal(
      buildNameDocument({ name: "odd", description: "Odd", parameters: "not a schema" }),
      "odd odd Odd",
    );
  });

  it("is always a prefix of the full document's words", () => {
    // The second view may only remove; it must not introduce a token the FTS
    // channel's document does not have, or the two views would rank different
    // vocabularies.
    const tool = {
      name: "get_weather",
      description: "Current weather",
      parameters: {
        properties: {
          location: { type: "string", description: "The city name to look up" },
          units: { type: "string", description: "Metric or imperial" },
        },
      },
    };
    const full = new Set(buildDocument(tool).split(" "));
    for (const word of buildNameDocument(tool).split(" ")) {
      assert.ok(full.has(word), `${word} is in the name view but not the full document`);
    }
  });
});
