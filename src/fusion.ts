/**
 * Score fusion for the retrieval channels.
 *
 * Kept apart from the zvec index so the arithmetic can be checked on its own:
 * this is the part that decides what "hybrid" means. It is deliberately not
 * zvec's native `weighted` reranker: that one normalizes each list analytically
 * and multiplies the weights as given, so it cannot renormalize over the lists
 * that actually returned hits — which is what the degradation paths in
 * `zvec-index.ts` need (see the note there about `multiQuerySync`).
 * `benchmarks/run_native_rerank.ts` measures how far the two rankings drift.
 */
import type { RankMatch } from "./bm25.ts";

/** One weight per retrieval channel; the index reads it, the sum is renormalized. */
export interface FusionWeights {
  dense: number;
  name: number;
  lexical: number;
}

/** The benchmark default: dense and lexical contribute equally. */
export const DENSE_WEIGHT = 0.5;
export const LEXICAL_WEIGHT = 0.5;

/**
 * Weights for a store that carries both dense views: 0.20 / 0.40 / 0.40.
 *
 * The property-name view is the better single channel (53.3 vs 50.1 R@1) but
 * loses 53 queries whose gold is only reachable through a per-property
 * description, so it enters at 0.40 and the full document stays at 0.20 — its
 * job is to cover those holes, not to rank. The lexical channel keeps the
 * whole document and 0.40.
 *
 * Fitted for the local MiniLM since 384-d vectors and BM25 carry comparable
 * signal. A stronger embedder gets its own weights; see `src/backend.ts`.
 */
export const HYBRID_WEIGHTS: FusionWeights = { dense: 0.2, name: 0.4, lexical: 0.4 };
/** The split on a store built without the second view. */
export const SINGLE_VIEW_WEIGHTS: FusionWeights = {
  dense: DENSE_WEIGHT,
  name: 0,
  lexical: LEXICAL_WEIGHT,
};

export interface SearchHit {
  id: string;
  score: number;
}

/**
 * Min-max normalize scores into [0, 1]; a flat channel contributes uniformly.
 *
 * A channel with a single hit normalizes to 0: with no spread there is no
 * evidence to weigh, and inventing a 1 would let one lone candidate dominate
 * the fusion.
 */
export function normalizeScores(hits: readonly SearchHit[]): Map<string, number> {
  const out = new Map<string, number>();
  if (hits.length === 0) return out;
  let lo = Number.POSITIVE_INFINITY;
  let hi = Number.NEGATIVE_INFINITY;
  for (const hit of hits) {
    if (hit.score < lo) lo = hit.score;
    if (hit.score > hi) hi = hit.score;
  }
  const span = hi - lo || 1;
  for (const hit of hits) out.set(hit.id, (hit.score - lo) / span);
  return out;
}

/**
 * Weighted score fusion over both channels, mirroring zvec's native reranker.
 * An id missing from one channel scores 0 there, so it can still win on the
 * other. The result is sorted best first and never truncated.
 */
export function fuseScores(
  dense: readonly SearchHit[],
  sparse: readonly SearchHit[],
  denseWeight: number,
  sparseWeight: number,
): RankMatch[] {
  return fuseLists([
    { hits: dense, weight: denseWeight },
    { hits: sparse, weight: sparseWeight },
  ]);
}

/** One channel's candidate list and the weight it enters the fusion with. */
export interface WeightedHits {
  hits: readonly SearchHit[];
  weight: number;
}

/**
 * Weighted score fusion over any number of channels.
 *
 * Weights are renormalized over the channels that actually returned something,
 * not over the channels that were offered. A channel that yields no hits — an
 * empty FTS result on a query the tokenizer drops, a store built without the
 * second dense view — must not silently shrink the remaining channels: with
 * `0.2 / 0.4 / 0.4` and no lexical hits, an unnormalized sum would rank dense
 * against a weight the caller never chose.
 */
export function fuseLists(lists: readonly WeightedHits[]): RankMatch[] {
  const active = lists
    .filter((list) => list.weight > 0 && list.hits.length > 0)
    .map((list) => ({ scores: normalizeScores(list.hits), weight: list.weight }));
  if (active.length === 0) return [];
  const total = active.reduce((sum, list) => sum + list.weight, 0);
  const merged = new Map<string, number>();
  for (const list of active) {
    const share = list.weight / total;
    for (const [id, score] of list.scores) {
      merged.set(id, (merged.get(id) ?? 0) + share * score);
    }
  }
  return [...merged.entries()]
    .map(([name, score]) => ({ name, score }))
    .sort((a, b) => b.score - a.score);
}

/** Cormack et al.'s damping constant; larger flattens the rank differences. */
export const RRF_K = 60;

/**
 * Reciprocal rank fusion: `score = Σ weight / (k + rank)`, rank 1-based.
 *
 * RRF reads only the order each channel produced, never the score magnitude, so
 * it cannot be dominated by a channel whose scores happen to span a wider range
 * — the failure mode the min-max fusion above can have when one channel is
 * confident and the other flat. That is also its cost: it throws away "how much
 * better" rank 1 was, which is why the weighted sum usually wins when both
 * channels are on the same scale.
 *
 * An id missing from a channel simply adds nothing, so a lone hit in one channel
 * still ranks.
 */
export function rrfScores(
  dense: readonly SearchHit[],
  sparse: readonly SearchHit[],
  k: number = RRF_K,
  denseWeight = 1,
  sparseWeight = 1,
): RankMatch[] {
  return rrfLists(
    [
      { hits: dense, weight: denseWeight },
      { hits: sparse, weight: sparseWeight },
    ],
    k,
  );
}

/** Reciprocal rank fusion over any number of channels; weights are not renormalized. */
export function rrfLists(lists: readonly WeightedHits[], k: number = RRF_K): RankMatch[] {
  const merged = new Map<string, number>();
  for (const list of lists) {
    if (list.weight === 0) continue;
    for (let i = 0; i < list.hits.length; i++) {
      const id = list.hits[i].id;
      merged.set(id, (merged.get(id) ?? 0) + list.weight / (k + i + 1));
    }
  }
  return [...merged.entries()]
    .map(([name, score]) => ({ name, score }))
    .sort((a, b) => b.score - a.score);
}
