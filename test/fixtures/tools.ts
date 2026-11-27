/**
 * Shared fixtures: a small bilingual tool corpus and a deterministic embedder.
 *
 * The embedder hashes the corpus tokenizer's output into a fixed-width bag of
 * tokens. It is not a semantic model — it is a stand-in that is stable across
 * runs and platforms, needs no weights and no network, and still puts
 * lexically similar texts close together. Enough to drive a real zvec
 * collection through its build, insert, query, fusion, and cache paths.
 *
 * Tests that must judge real retrieval quality use `scripts/smoke.ts`, which
 * downloads the actual model.
 */
import { buildDocument, buildNameDocument, type ToolDocumentSource } from "../../src/document.ts";
import type { EmbedFn } from "../../src/model.ts";
import type { ToolDocument } from "../../src/signature.ts";

/** Width of the vectors `createHashEmbedder` produces. */
export const FIXTURE_DIM = 64;

/** Model id for the fixture embedder; keeps its cache apart from real models. */
export const FIXTURE_MODEL_ID = "test/hash-embedder";

/**
 * Deterministic hashing embedder over the same tokens the sparse channel uses,
 * so CJK bigrams contribute to the dense vector as well.
 */
export function createHashEmbedder(dim: number = FIXTURE_DIM): EmbedFn {
  return async (texts) =>
    texts.map((text) => {
      const vector = new Array<number>(dim).fill(0);
      for (const token of tokenizeForEmbedding(text)) {
        vector[Math.abs(fnv1a(token)) % dim] += 1;
      }
      const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0)) || 1;
      return vector.map((value) => value / norm);
    });
}

function fnv1a(token: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < token.length; i++) {
    hash ^= token.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash;
}

/** Latin words plus CJK bigrams, without the stopword filter the sparse space applies. */
function tokenizeForEmbedding(text: string): string[] {
  const tokens: string[] = [];
  for (const raw of text.match(/[a-z0-9_]+/gi) ?? []) tokens.push(raw.toLowerCase());
  for (const run of text.match(/[\u4e00-\u9fff]+/g) ?? []) {
    if (run.length === 1) {
      tokens.push(run);
      continue;
    }
    for (let i = 0; i < run.length - 1; i++) tokens.push(run.slice(i, i + 2));
  }
  return tokens;
}

function params(properties: Record<string, string>, required: string[] = []) {
  return {
    type: "object",
    properties: Object.fromEntries(
      Object.entries(properties).map(([name, description]) => [
        name,
        { type: "string", description },
      ]),
    ),
    required: required,
  };
}

/**
 * Twelve tools in the shape the host hands over, two of them with a Chinese
 * description and two namespaced like an MCP server. `FIXTURE_TOOLS` is what
 * `buildDocument` makes of them, so the index and the extension are always
 * ranked over identical text.
 */
export const FIXTURE_TOOL_DEFS: ToolDocumentSource[] = [
  {
    name: "send_email",
    description: "Send an email message to a recipient.",
    parameters: params({ to: "Recipient address", body: "Message body", subject: "Subject line" }, [
      "to",
    ]),
  },
  {
    name: "search_messages",
    description: "Search chat messages by keyword and channel.",
    parameters: params({ query: "Keyword to look for", channel: "Channel to search" }, ["query"]),
  },
  {
    name: "get_weather",
    description: "Get the current weather and forecast for a city.",
    parameters: params({ city: "City name", unit: "Temperature unit" }, ["city"]),
  },
  {
    name: "describe_table",
    description: "Describe the columns and types of a database table.",
    parameters: params({ table: "Table name" }, ["table"]),
  },
  {
    name: "run_sql",
    description: "Execute a read-only SQL query against the warehouse.",
    parameters: params({ sql: "Query text" }, ["sql"]),
  },
  {
    name: "create_issue",
    description: "Open a GitHub issue with title, body and labels.",
    parameters: params({ repo: "Repository", title: "Issue title" }, ["repo", "title"]),
    namespace: {
      name: "mcp__github",
      description: "GitHub server",
      instructions: "Use for repository work",
    },
  },
  {
    name: "list_pull_requests",
    description: "List GitHub pull requests in a repository.",
    parameters: params({ repo: "Repository", state: "Open or closed" }, ["repo"]),
    namespace: {
      name: "mcp__github",
      description: "GitHub server",
      instructions: "Use for repository work",
    },
  },
  {
    name: "archive_conversation",
    description: "Archive a chat conversation so it disappears from the inbox.",
    parameters: params({ conversation_id: "Conversation to archive" }, ["conversation_id"]),
  },
  {
    name: "translate_text",
    description: "Translate text between languages.",
    parameters: params({ text: "Text to translate", target_lang: "Target language" }, ["text"]),
  },
  {
    name: "send_dingtalk_message",
    description: "给钉钉群发送一条消息 Send a message to a DingTalk group chat.",
    parameters: params({ group: "Group chat", text: "Message text" }, ["group"]),
  },
  {
    name: "query_stock_price",
    description: "查询股票的最新股价和涨跌幅 Fetch the latest stock price and change for a ticker.",
    parameters: params({ ticker: "Stock ticker" }, ["ticker"]),
  },
  {
    name: "rotate_credentials",
    description: "Rotate the API credentials of a service.",
    parameters: params({ service: "Service name" }, ["service"]),
  },
];

/** The indexed documents, derived from the definitions above. */
export const FIXTURE_TOOLS: ToolDocument[] = FIXTURE_TOOL_DEFS.map((tool) => ({
  id: tool.name,
  text: buildDocument(tool),
}));

/**
 * The same corpus carrying both dense views, as the shipped extension builds
 * it. The index decides whether to add the `names` vector field by looking for
 * this field on every document, so these two fixtures exercise both schemas.
 */
export const FIXTURE_TOOLS_WITH_NAMES: ToolDocument[] = FIXTURE_TOOL_DEFS.map((tool) => ({
  id: tool.name,
  text: buildDocument(tool),
  names: buildNameDocument(tool),
}));

/** Queries whose top hit is stable under the fixture embedder, in both languages. */
export const FIXTURE_QUERIES: ReadonlyArray<{ query: string; expected: string }> = [
  { query: "send an email message to a recipient", expected: "send_email" },
  { query: "search chat messages by keyword", expected: "search_messages" },
  { query: "current weather forecast for a city", expected: "get_weather" },
  { query: "describe the columns of a database table", expected: "describe_table" },
  { query: "execute a read-only sql query", expected: "run_sql" },
  { query: "open a github issue with title and labels", expected: "create_issue" },
  { query: "list github pull requests in a repository", expected: "list_pull_requests" },
  { query: "archive a chat conversation", expected: "archive_conversation" },
  { query: "translate text between languages", expected: "translate_text" },
  { query: "给钉钉群发送一条消息", expected: "send_dingtalk_message" },
  { query: "查询股票的最新股价", expected: "query_stock_price" },
  { query: "rotate the api credentials of a service", expected: "rotate_credentials" },
];
