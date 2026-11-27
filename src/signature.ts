/**
 * The corpus key: what decides whether a persisted index may be reused.
 *
 * Kept apart from the zvec index so it stays a pure hash over (model, corpus)
 * that can be tested without the native library.
 */
import { currentModelId } from "./model.ts";

/**
 * Bumped whenever the on-disk layout changes in a way the corpus hash cannot
 * see — a new field, a different index, another tokenizer.
 *
 * The hash alone is not enough: a store built by an older release has the same
 * id/text pairs, so the signature matches, ZVecOpen happily opens it, and every
 * query against the new field fails at runtime. Bumping this makes the old
 * cache unreachable instead of silently degraded.
 *
 *   v1 — TF-IDF sparse field (`sparse`), vocabulary in meta.json
 *   v2 — FTS index over a `text` scalar field, no vocabulary
 *   v3 — second dense vector field (`names`) over the property-name view
 */
export const INDEX_VERSION = "v3-two-views";

export interface ToolDocument {
  /** Unique tool name; doubles as the zvec primary key. */
  id: string;
  /** Searchable text built from name, description, schema, namespace. */
  text: string;
  /**
   * The second dense view: `text` with per-property descriptions dropped.
   * Absent on a corpus indexed without it, which is why the signature folds it
   * in only when present.
   */
  names?: string;
}

/**
 * FNV-1a over the index version, the model id and every document's id and full
 * text, in id order.
 *
 * Five properties matter here, and each one is a bug this key already had:
 *   - content, not length: an edited description that happens to keep the byte
 *     count must not reuse the old vectors;
 *   - sorted, not call order: the host registry is not order-stable (MCP
 *     servers connect concurrently), so an order-only difference must not
 *     trigger a rebuild;
 *   - the model id is part of the key because vectors from different models
 *     have different dimensions and live in different spaces; a cached store
 *     from one model must never be opened under another;
 *   - the index version is part of the key because the same documents may be
 *     written under a different schema; see `INDEX_VERSION`;
 *   - every vector field's text is part of the key: two tools with the same
 *     `text` but a different property-name view produce different vectors in
 *     the `names` field, so reusing the store would serve stale neighbours;
 *   - the layout string is part of the key because the FTS tokenizer is fixed
 *     at index-build time: the same corpus indexed with `standard` and with
 *     `ngram` produces different token streams, and reopening one as the other
 *     silently returns the wrong hits.
 */
export function corpusSignature(
  documents: readonly ToolDocument[],
  modelId: string = currentModelId(),
  layout: string = "",
): string {
  let hash = 0x811c9dc5;
  const feed = (text: string): void => {
    for (let i = 0; i < text.length; i++) {
      hash ^= text.charCodeAt(i);
      hash = Math.imul(hash, 0x01000193);
    }
  };
  feed(INDEX_VERSION);
  feed("\u0002");
  feed(modelId);
  feed("\u0002");
  feed(layout);
  feed("\u0002");
  for (const doc of [...documents].sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))) {
    feed(doc.id);
    feed("\u0000");
    feed(doc.text);
    if (doc.names !== undefined) {
      feed("\u0003");
      feed(doc.names);
    }
    feed("\u0001");
  }
  return (hash >>> 0).toString(36);
}
