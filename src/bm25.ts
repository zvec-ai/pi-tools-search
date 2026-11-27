/**
 * Fallback ranker: Okapi BM25 over the same documents.
 *
 * Used when zvec cannot load or fails mid-session, so a broken native module
 * degrades to lexical search instead of leaving the model with no tools.
 * Parameters follow Pi's built-in ranker (k1=1.2, b=0.75); the tokenizer is
 * ours, so Chinese still gets bigram matching.
 */
import { tokenizeContent } from "./sparse.ts";

export interface RankDocument {
  id: string;
  text: string;
}

export interface RankMatch {
  name: string;
  score: number;
}

const K1 = 1.2;
const B = 0.75;

export function bm25Rank(
  query: string,
  documents: readonly RankDocument[],
  limit: number,
): RankMatch[] {
  const queryTerms = [...new Set(tokenizeContent(query))];
  if (queryTerms.length === 0 || documents.length === 0 || limit <= 0) return [];

  const docs = documents.map((doc) => {
    const counts = new Map<string, number>();
    const tokens = tokenizeContent(doc.text);
    for (const tok of tokens) counts.set(tok, (counts.get(tok) ?? 0) + 1);
    return { id: doc.id, counts, length: tokens.length };
  });

  const avgLength = docs.reduce((sum, doc) => sum + doc.length, 0) / docs.length || 1;
  const df = new Map<string, number>();
  for (const term of queryTerms) {
    df.set(term, docs.filter((doc) => doc.counts.has(term)).length);
  }

  const scored: RankMatch[] = [];
  for (const doc of docs) {
    let score = 0;
    for (const term of queryTerms) {
      const tf = doc.counts.get(term);
      if (!tf) continue;
      const n = df.get(term) ?? 0;
      const idf = Math.log(1 + (docs.length - n + 0.5) / (n + 0.5));
      score += (idf * (tf * (K1 + 1))) / (tf + K1 * (1 - B + (B * doc.length) / avgLength));
    }
    if (score > 0) scored.push({ name: doc.id, score });
  }

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, limit);
}
