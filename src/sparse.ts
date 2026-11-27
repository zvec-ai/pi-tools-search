/**
 * Sparse channel: TF-IDF term-weight vectors.
 *
 * Two departures from plain punctuation splitting, both deliberate:
 * - `_` counts as a word character, so `Get_Property_Details` stays one term
 *   instead of becoming `get` / `property` / `detail`. Identifiers carry most
 *   of the signal in a catalog of near-duplicate names, and once they are
 *   split, `get_property` and `get_property_details` look alike. The cost is
 *   camelCase: `getPropertyDetails` is not split either, so it only matches a
 *   query that spells it the same way.
 * - CJK runs become overlapping character bigrams, which needs no dictionary:
 *   `消息` is indexed whether or not a word segmenter would agree it is one
 *   word.
 */

export type SparseVector = Record<number, number>; // vocab index -> weight

const TOKEN_RE = /[a-z0-9_]+/gi;

export function tokenize(text: string): string[] {
  const tokens: string[] = [];
  for (const raw of text.match(TOKEN_RE) ?? []) {
    tokens.push(raw.toLowerCase());
  }
  for (const run of text.match(/[\u4e00-\u9fff]+/g) ?? []) {
    if (run.length === 1) {
      tokens.push(run);
      continue;
    }
    for (let i = 0; i < run.length - 1; i++) {
      tokens.push(run.slice(i, i + 2));
    }
  }
  return tokens;
}

const STOPWORDS = new Set([
  "a",
  "an",
  "the",
  "to",
  "for",
  "of",
  "in",
  "on",
  "with",
  "and",
  "or",
  "is",
  "are",
  "be",
  "me",
  "my",
  "i",
  "you",
  "your",
  "it",
  "that",
  "this",
  "please",
  "can",
  "could",
  "would",
  "do",
  "does",
  "did",
  "at",
  "by",
  "from",
]);

export function tokenizeContent(text: string): string[] {
  return tokenize(text).filter((t) => !STOPWORDS.has(t));
}

export interface SparseSpaceJSON {
  vocab: [string, number][];
  idf: number[];
  n: number;
}

export class SparseSpace {
  readonly vocab = new Map<string, number>();
  private idf: number[] = [];
  private n = 0;

  /** Learn vocabulary + IDF from the corpus, return one vector per text (same order). */
  fitTransform(texts: string[]): SparseVector[] {
    const docTokens = texts.map((t) => tokenizeContent(t));
    this.n = texts.length;
    for (const toks of docTokens) {
      for (const term of new Set(toks)) {
        if (!this.vocab.has(term)) this.vocab.set(term, this.vocab.size);
      }
    }
    const df = new Array(this.vocab.size).fill(0);
    for (const toks of docTokens) {
      for (const term of new Set(toks)) df[this.vocab.get(term)!]++;
    }
    this.idf = df.map((d) => Math.log(1 + (this.n - d + 0.5) / (d + 0.5)));
    return docTokens.map((toks) => this.weight(toks));
  }

  /** Turn a query into the same kind of vector. */
  transform(text: string): SparseVector {
    return this.weight(tokenizeContent(text));
  }

  private weight(tokens: string[]): SparseVector {
    const tf = new Map<number, number>();
    for (const tok of tokens) {
      const idx = this.vocab.get(tok);
      if (idx === undefined) continue;
      tf.set(idx, (tf.get(idx) ?? 0) + 1);
    }
    const vec: SparseVector = {};
    let norm = 0;
    for (const [idx, count] of tf) {
      const w = ((count * (1.2 + 1)) / (count + 1.2)) * this.idf[idx];
      vec[idx] = w;
      norm += w * w;
    }
    norm = Math.sqrt(norm) || 1;
    for (const idx of Object.keys(vec)) {
      vec[Number(idx)] /= norm;
    }
    return vec;
  }

  toJSON(): SparseSpaceJSON {
    return { vocab: [...this.vocab.entries()], idf: this.idf, n: this.n };
  }

  static fromJSON(data: SparseSpaceJSON): SparseSpace {
    const space = new SparseSpace();
    for (const [term, idx] of data.vocab) space.vocab.set(term, idx);
    space.idf = data.idf;
    space.n = data.n;
    return space;
  }
}
