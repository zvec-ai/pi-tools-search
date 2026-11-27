/**
 * Two-process smoke test that mirrors how Pi actually runs:
 *   npx tsx scripts/smoke.ts build  <dir>   first start: build index, query, exit
 *   npx tsx scripts/smoke.ts reopen <dir>   later start: open from disk, query, exit
 * or `npm run smoke`, which runs both against a temporary directory.
 *
 * Neither run closes the collection explicitly; the process just exits, which is
 * how Pi quits, so a clean exit here also proves the resolved onnxruntime-node
 * survives teardown. `scripts/smoke-package.ts` repeats that exit path against the
 * packed tarball installed as a dependency — the topology Pi really uses.
 *
 * This is the only check that downloads real model weights (~57 MB for the
 * default bekko table, ~470 MB with `EMBED_MODEL=minilm`, cached under
 * `PI_TOOLS_SEARCH_MODEL_CACHE`), so it is opt-in: `npm test` does not run it.
 */
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { defaultSpec } from "../src/embedder.ts";
import { ZvecToolIndex } from "../src/zvec-index.ts";

const mode = process.argv[2] ?? "all";
const dir = process.argv[3];

// `all` drives the two real processes itself, into a temporary store, so
// `npm run smoke` is one command. Pass `build <dir>` or `reopen <dir>` to run a
// single step against a store you want to keep and inspect.
if (mode === "all") {
  const root = mkdtempSync(join(tmpdir(), "pi-tools-search-smoke-"));
  let failed = false;
  try {
    for (const step of ["build", "reopen"]) {
      const child = spawnSync(
        process.execPath,
        ["--import", "tsx", fileURLToPath(import.meta.url), step, root],
        { stdio: "inherit" },
      );
      if (child.status !== 0) failed = true;
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
  process.exit(failed ? 1 : 0);
}

if (mode !== "build" && mode !== "reopen") {
  throw new Error("usage: scripts/smoke.ts [all | <build|reopen> <dir>]");
}
if (!dir) throw new Error("usage: scripts/smoke.ts <build|reopen> <dir>");

const docs = [
  {
    id: "send_email",
    text: "send_email Send an email message to a recipient. Parameters: to (string, required) body (string) subject (string)",
  },
  {
    id: "search_messages",
    text: "search_messages Search chat messages by keyword and channel. Parameters: query (string, required) channel (string)",
  },
  {
    id: "get_weather",
    text: "get_weather Get the current weather and forecast for a city. Parameters: city (string, required) unit (string)",
  },
  {
    id: "describe_table",
    text: "describe_table Describe the columns and types of a database table. Parameters: table (string, required)",
  },
  {
    id: "run_sql",
    text: "run_sql Execute a read-only SQL query against the warehouse. Parameters: sql (string, required)",
  },
  {
    id: "create_calendar_event",
    text: "create_calendar_event Schedule a calendar event with attendees. Parameters: title (string, required) start (string) attendees (array)",
  },
  {
    id: "list_pull_requests",
    text: "list_pull_requests List GitHub pull requests in a repository. Parameters: repo (string, required) state (string)",
  },
  {
    id: "create_issue",
    text: "create_issue Open a GitHub issue with title, body and labels. Parameters: repo (string, required) title (string) body (string)",
  },
  {
    id: "send_dingtalk_message",
    text: "send_dingtalk_message Send a message to a DingTalk group chat. Parameters: group (string, required) text (string)",
  },
  {
    id: "upload_file",
    text: "upload_file Upload a local file to cloud storage. Parameters: path (string, required) bucket (string)",
  },
  {
    id: "read_file",
    text: "read_file Read the contents of a text file. Parameters: path (string, required)",
  },
  {
    id: "web_search",
    text: "web_search Search the public web for a query. Parameters: query (string, required)",
  },
  {
    id: "translate_text",
    text: "translate_text Translate text between languages. Parameters: text (string, required) target_lang (string)",
  },
  {
    id: "get_stock_price",
    text: "get_stock_price Fetch the latest stock quote for a ticker. Parameters: ticker (string, required)",
  },
  {
    id: "create_todo",
    text: "create_todo Create a task in the todo list. Parameters: title (string, required) due (string)",
  },
  {
    id: "get_retention_policy",
    text: "get_retention_policy Read the data retention policy for a dataset. Parameters: dataset (string, required)",
  },
  {
    id: "rotate_credentials",
    text: "rotate_credentials Rotate API credentials for a service. Parameters: service (string, required)",
  },
  {
    id: "archive_conversation",
    text: "archive_conversation Archive a chat conversation so it disappears from the inbox. Parameters: conversation_id (string, required)",
  },
  {
    id: "delete_message",
    text: "delete_message Permanently delete a single message. Parameters: message_id (string, required)",
  },
  {
    id: "schedule_report",
    text: "schedule_report Schedule a recurring analytics report by email. Parameters: report (string, required) cron (string)",
  },
];

const index = await ZvecToolIndex.openOrBuild(
  docs,
  join(dir, "index"),
  join(dir, "index.meta.json"),
);
console.log(
  `[${mode}] origin=${index.origin} fallback=${index.isFallback} buildMs=${index.buildMs}`,
);

const expectations: Array<[string, string]> = [
  ["send an email to my manager", "send_email"],
  ["what's the weather in Shanghai tomorrow", "get_weather"],
  ["open a github issue about the login bug", "create_issue"],
  ["show me the database columns", "describe_table"],
];

/**
 * potion-code is trained on code and English only: its 63,457-token vocabulary
 * contains no Chinese, so a Chinese query embeds to the zero vector and falls
 * through to BM25, which sees one unbroken term. The shipped default (bekko)
 * has a 200k WordPiece vocabulary over 40 languages, so these probes run on a
 * fresh install and only skip under `EMBED_MODEL=potion`.
 */
const chineseCapable = defaultSpec().id !== "minishlab/potion-code-16M-v2";
if (chineseCapable) {
  expectations.push(
    ["帮我给老板发一封邮件", "send_email"],
    ["查一下明天的天气预报", "get_weather"],
    ["把这个会话归档掉", "archive_conversation"],
  );
} else {
  console.log("[smoke] skipping the 3 Chinese probes: potion has no Chinese vocabulary");
  console.log("[smoke] unset EMBED_MODEL (bekko) to run them");
}

let top1 = 0;
for (const [query, expected] of expectations) {
  const started = Date.now();
  const hits = await index.search(query, 3);
  const ms = Date.now() - started;
  const ok = hits[0]?.name === expected;
  if (ok) top1++;
  console.log(
    `${ok ? "PASS" : "FAIL"} ${ms}ms "${query}" → ${hits.map((h) => `${h.name}:${h.score.toFixed(3)}`).join(", ")}`,
  );
}

console.log(`[${mode}] top1 ${top1}/${expectations.length}`);
process.exit(top1 === expectations.length ? 0 : 1);
