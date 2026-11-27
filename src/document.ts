/**
 * The tool search document, kept byte-identical to Pi's own
 * `createToolSearchDocument` (dist/extensions/tool-search/tool.js).
 *
 * It lives in its own module so a benchmark can rank exactly the text Pi
 * ranks — the extension calls it, and so does the harness. Same document,
 * different ranker: that is the whole experiment.
 */

/** The subset of Pi's ToolInfo this builder reads, so the module needs no Pi import. */
export interface ToolDocumentSource {
  name: string;
  description?: string;
  parameters?: unknown;
  namespace?: {
    name: string;
    description?: string;
    instructions?: string;
  };
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Schema descriptions and property names, recursively. */
function schemaText(schema: unknown, parts: string[]): void {
  if (!isObject(schema)) return;
  if (typeof schema.description === "string") parts.push(schema.description);
  if (isObject(schema.properties)) {
    for (const [name, property] of Object.entries(schema.properties)) {
      parts.push(name);
      schemaText(property, parts);
    }
  }
  schemaText(schema.items, parts);
  for (const key of ["anyOf", "oneOf", "allOf"]) {
    const variants = schema[key];
    if (Array.isArray(variants)) for (const variant of variants) schemaText(variant, parts);
  }
}

/** Property names only, recursively: no per-property descriptions. */
function schemaNames(schema: unknown, parts: string[]): void {
  if (!isObject(schema)) return;
  if (isObject(schema.properties)) {
    for (const [name, property] of Object.entries(schema.properties)) {
      parts.push(name);
      schemaNames(property, parts);
    }
  }
  schemaNames(schema.items, parts);
  for (const key of ["anyOf", "oneOf", "allOf"]) {
    const variants = schema[key];
    if (Array.isArray(variants)) for (const variant of variants) schemaNames(variant, parts);
  }
}

/** Everything worth ranking: the name, its words, the description, params, namespace. */
export function buildDocument(tool: ToolDocumentSource): string {
  const parts = [tool.name, tool.name.replaceAll("_", " "), tool.description ?? ""];
  schemaText(tool.parameters, parts);
  if (tool.namespace) {
    parts.push(
      tool.namespace.name,
      tool.namespace.description ?? "",
      tool.namespace.instructions ?? "",
    );
  }
  return parts.filter((part) => part.trim()).join(" ");
}

/**
 * The second dense view: the same document with every per-property `description`
 * dropped, keeping the property names.
 *
 * The parameter block is more than half prose — 33 tokens at p50 against 14 for
 * the tool description, while a tool has 2.5 distinct property names — and a
 * mean-pooled 384-d vector spends that budget repeating what the description
 * already says. Removing only those sentences is worth +1.5pp R@1 and +1.9pp
 * R@4 on the dense channel alone; removing the whole block loses more than it
 * gains. The lexical channel keeps `buildDocument` untouched: property names
 * are its exact-match anchors, and 53 queries reach the gold only through a
 * per-property description (`benchmarks/REPORT.md` §5.2).
 *
 * Not the same thing as `name + description`: this keeps the property names.
 */
export function buildNameDocument(tool: ToolDocumentSource): string {
  const parts = [tool.name, tool.name.replaceAll("_", " "), tool.description ?? ""];
  const names: string[] = [];
  schemaNames(tool.parameters, names);
  parts.push(...new Set(names));
  if (tool.namespace) {
    parts.push(
      tool.namespace.name,
      tool.namespace.description ?? "",
      tool.namespace.instructions ?? "",
    );
  }
  // Trimmed per part, unlike `buildDocument`: Pi's field values can carry a
  // trailing newline, and reproducing that double space would make this view
  // differ from the one the ablation measured (same tokens, different bytes).
  return parts
    .map((part) => part.trim())
    .filter((part) => part.length > 0)
    .join(" ");
}
