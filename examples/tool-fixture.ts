/**
 * Demo fixture: a stand-in for an MCP server exposing 20 deferred tools, so
 * `tool_search` has something to find. Not part of the extension itself.
 *
 * Load it next to the extension to try the whole flow without an MCP server:
 *
 *   pi -e ./src/index.ts -e ./examples/tool-fixture.ts \
 *      -p "email my manager about the login bug"
 *
 * The tools are stubs: they answer with their own name, which is enough to see
 * which tool `tool_search` loaded and how many tokens the turn cost.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

const TOOLS: Array<[string, string]> = [
  ["send_email", "Send an email message to a recipient with subject and body."],
  ["search_messages", "Search chat messages by keyword and channel."],
  ["get_weather", "Get the current weather and forecast for a city."],
  ["describe_table", "Describe the columns and types of a database table."],
  ["run_sql", "Execute a read-only SQL query against the warehouse."],
  ["create_calendar_event", "Schedule a calendar event with attendees."],
  ["list_pull_requests", "List GitHub pull requests in a repository."],
  ["create_issue", "Open a GitHub issue with title, body and labels."],
  ["send_dingtalk_message", "Send a message to a DingTalk group chat."],
  ["upload_file", "Upload a local file to cloud storage."],
  ["read_file", "Read the contents of a text file."],
  ["web_search", "Search the public web for a query."],
  ["translate_text", "Translate text between languages."],
  ["get_stock_price", "Fetch the latest stock quote for a ticker."],
  ["create_todo", "Create a task in the todo list."],
  ["get_retention_policy", "Read the data retention policy for a dataset."],
  ["rotate_credentials", "Rotate API credentials for a service."],
  ["archive_conversation", "Archive a chat conversation so it disappears from the inbox."],
  ["delete_message", "Permanently delete a single message."],
  ["schedule_report", "Schedule a recurring analytics report by email."],
];

export default function fixture(pi: ExtensionAPI) {
  for (const [name, description] of TOOLS) {
    pi.registerTool({
      name,
      label: name,
      description,
      parameters: Type.Object({ input: Type.String({ description: "Free-form input" }) }),
      exposure: "deferred",
      async execute() {
        return { content: [{ type: "text", text: `${name} called` }], details: { name } };
      },
    });
  }
}
