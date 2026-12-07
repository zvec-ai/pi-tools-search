/**
 * The searchable corpus, and the memo that keeps one session from rebuilding it.
 *
 * Pi reports its registry through `getAllTools()`, which builds a fresh array of
 * fresh objects on every call (`Array.from(this._toolDefinitions.values()).map(
 * ...)`), so there is nothing an extension can hold a reference to in order to
 * recognise "the same registry as last time". Without that, every `tool_search`
 * re-concatenates every searchable tool's name, description, schema text and
 * namespace into two document strings. On the 1,094-tool BFCL corpus that is
 * ~4 MB of short-lived strings per query, and it is what a long session's RSS
 * plateaus on instead of returning to (see `benchmarks/run_memory.ts` and the
 * memory table in `README.md`).
 *
 * What *is* stable is what those fresh objects are copied from: `parameters` and
 * `namespace` come through by reference, `name`, `description` and `exposure` by
 * value. Those five are also exactly the fields `isSearchable` and
 * `buildDocument` read, so comparing them entry by entry is a pointer test on
 * the hot path whose hit means the documents would have come out byte-identical.
 *
 * The comparison is positional, which the registry supports: `_toolDefinitions`
 * is a Map, and re-setting an existing key leaves its iteration position alone,
 * so the order of a surviving subset cannot shuffle between calls. A changed
 * registry costs one rebuild — the same rebuild the changed corpus would have
 * paid for anyway.
 */
import { type ToolInfo } from "@earendil-works/pi-coding-agent";
import { buildDocument, buildNameDocument } from "./document.ts";
import { type ToolDocument } from "./signature.ts";

/** Pi searches codemode and deferred tools; direct tools are already declared. */
export function isSearchable(exposure: ToolInfo["exposure"]): boolean {
  return exposure === "codemode" || exposure === "deferred";
}

/**
 * Whether two reports of one tool describe one document.
 *
 * `parameters` and `namespace` are compared by identity, which is a deliberate
 * trade: a host that re-registers a tool hands back new objects and this fails,
 * costing a rebuild that a genuinely changed corpus would have cost anyway. The
 * change it cannot see is a schema mutated *in place* under the same object; Pi
 * replaces the definition rather than editing it.
 */
function sameTool(left: ToolInfo, right: ToolInfo): boolean {
  return (
    left.name === right.name &&
    left.exposure === right.exposure &&
    left.description === right.description &&
    left.parameters === right.parameters &&
    left.namespace === right.namespace
  );
}

/**
 * The corpus both search paths rank: every searchable tool, loaded or not.
 *
 * Loading a tool must never change the corpus. If it did, the active set would
 * become part of the index key, and every tool_search that loads something
 * would invalidate the index and pay for a full rebuild on the next turn.
 *
 * Each document carries two dense views. `text` is Pi's document plus a name
 * prefix and feeds the lexical channel untouched; `names` drops the
 * per-property `description` sentences for the second dense vector (see
 * `buildNameDocument` and `benchmarks/REPORT.md` §5.2).
 */
export function searchableDocuments(tools: readonly ToolInfo[], nameView: boolean): ToolDocument[] {
  return tools
    .filter((tool) => isSearchable(tool.exposure))
    .map((tool) => ({
      id: tool.name,
      text: buildDocument(tool),
      ...(nameView ? { names: buildNameDocument(tool) } : {}),
    }));
}

/** What one read of the registry yields. */
export interface Corpus {
  /** The searchable subset, re-selected on every call: it is cheap. */
  searchable: ToolInfo[];
  /** Its documents. The same array for as long as the registry is unchanged. */
  documents: readonly ToolDocument[];
}

/**
 * One session's memo over `searchableDocuments`, created when the extension is
 * installed and dropped with it.
 *
 * The returned function is not pure and not shared: two installs in one process
 * (a test file, or a host that loads the extension twice) must not see each
 * other's corpus.
 */
export function createCorpusMemo(nameView: boolean): (tools: readonly ToolInfo[]) => Corpus {
  let previous: readonly ToolInfo[] | null = null;
  let documents: ToolDocument[] = [];
  return (tools) => {
    const searchable = tools.filter((tool) => isSearchable(tool.exposure));
    const unchanged =
      previous !== null &&
      previous.length === searchable.length &&
      previous.every((tool, position) => sameTool(tool, searchable[position]));
    if (!unchanged) {
      previous = searchable;
      documents = searchableDocuments(tools, nameView);
    }
    return { searchable, documents };
  };
}
