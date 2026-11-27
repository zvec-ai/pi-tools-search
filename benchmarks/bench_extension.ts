/**
 * Test-fixture extension for the end-to-end benchmark.
 *
 * It registers the BFCL tool subset described by `$PI_BENCH_SPEC` either as
 * `direct` tools (the "declare everything up front" configuration) or as
 * `deferred` tools (the configuration where `tool_search` has to find them).
 * Every tool is a stub: the benchmark only cares about which tool the model
 * asks for and how many prompt tokens that took.
 *
 * Not loaded by a normal Pi session — `run_e2e.py` passes it with `-e`.
 */
import { readFileSync } from "node:fs";
import { Type } from "typebox";

interface BenchTool {
  name: string;
  description: string;
  parameters?: unknown;
}

interface Spec {
  mode: "direct" | "deferred";
  tools: BenchTool[];
}

const TYPE_MAP: Record<string, string> = {
  dict: "object",
  integer: "integer",
  float: "number",
  number: "number",
  double: "number",
  string: "string",
  boolean: "boolean",
};

/** BFCL schemas use `type: "dict"`; JSON Schema wants `object`. Children are mapped too. */
function toJsonSchema(schema: unknown): unknown {
  if (typeof schema !== "object" || schema === null) return { type: "object", properties: {} };
  const record = schema as Record<string, unknown>;
  const out: Record<string, unknown> = {};
  if (typeof record.type === "string") {
    const mapped = TYPE_MAP[record.type] ?? record.type;
    out.type = mapped === "array" ? "array" : mapped;
  }
  if (typeof record.description === "string") out.description = record.description;
  if (Array.isArray(record.enum)) out.enum = record.enum;
  if (record.properties && typeof record.properties === "object") {
    const properties: Record<string, unknown> = {};
    for (const [name, child] of Object.entries(record.properties as Record<string, unknown>)) {
      properties[name] = toJsonSchema(child);
    }
    out.properties = properties;
    out.type = "object";
  }
  if (Array.isArray(record.required)) out.required = record.required;
  if (record.items) out.items = toJsonSchema(record.items);
  if (out.type === "object" && !out.properties) out.properties = {};
  return out;
}

export default function benchTools(pi: {
  registerTool: (definition: Record<string, unknown>) => void;
}) {
  const specPath = process.env.PI_BENCH_SPEC;
  if (!specPath) return;
  const spec = JSON.parse(readFileSync(specPath, "utf8")) as Spec;
  const direct = spec.mode === "direct";

  for (const tool of spec.tools) {
    pi.registerTool({
      name: tool.name,
      label: tool.name,
      description: tool.description || tool.name,
      parameters: Type.Unsafe(toJsonSchema(tool.parameters) as never),
      exposure: direct ? "direct" : "deferred",
      defaultActive: direct,
      async execute() {
        return { content: [{ type: "text" as const, text: "ok" }], details: {} };
      },
    });
  }
}
