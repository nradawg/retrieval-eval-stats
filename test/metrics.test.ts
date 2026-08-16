import { describe, expect, it } from 'vitest';
import {
  RetrievalEvalError,
  buildQrels,
  buildRun,
  evaluateRun,
  type Judgment,
  type RunEntry,
} from '../src/index.js';

/** Builds a run for one topic from a ranked list of document identifiers. */
function ranked(topic: string, docIds: readonly string[]): RunEntry[] {
  return docIds.map((docId, i) => ({ topic, docId, score: 1000 - i }));
}

/** Builds a run in which the listed groups share a score, so their internal order is undefined. */
function tied(topic: string, groups: readonly (readonly string[])[]): RunEntry[] {
  const out: RunEntry[] = [];
  groups.forEach((group, i) => {
    for (const docId of group) out.push({ topic, docId, score: 1000 - i });
  });
  return out;
}

function codeOf(fn: () => unknown): string {
  try {
    fn();
  } catch (error) {
    if (error instanceof RetrievalEvalError) return error.code;
    throw error;
  }
  throw new Error('expected the call to throw');
}

const DISC = (rank: number) => 1 / Math.log2(rank + 1);

/**
 * The wrong implementation this repository exists to rule out: the ideal ranking is taken from
 * the documents the run happened to return, so a run is graded against itself.
 */
function naiveNdcg(gainsInRankOrder: readonly number[]): number {
  let dcg = 0;
  gainsInRankOrder.forEach((g, i) => {
    dcg += g * DISC(i + 1);
  });
  const ideal = [...gainsInRankOrder].sort((a, b) => b - a);
  let idcg = 0;
  ideal.forEach((g, i) => {
    idcg += g * DISC(i + 1);
  });
  return idcg === 0 ? 0 : dcg / idcg;
}

// Five judged documents for one topic. Four of them are relevant at the default threshold of 1.
const GRADED: Judgment[] = [
  { topic: '1', docId: 'd1', gain: 3 },
  { topic: '1', docId: 'd2', gain: 3 },
  { topic: '1', docId: 'd3', gain: 2 },
  { topic: '1', docId: 'd4', gain: 1 },
  { topic: '1', docId: 'd5', gain: 0 },
];
const GRADED_IDCG = 3 * DISC(1) + 3 * DISC(2) + 2 * DISC(3) + 1 * DISC(4);

describe('the ideal ranking comes from the judgments, not from the run', () => {
  it('does not award a near perfect score to a run that returned one relevant document', () => {
    const qrels = buildQrels(GRADED);
    const run = buildRun(ranked('1', ['d3']));
    const result = evaluateRun(run, qrels, { k: 10, unjudged: 'irrelevant' });

    expect(naiveNdcg([2])).toBe(1);
    expect(result.perTopic[0]?.ndcg?.expected).toBeCloseTo((2 * DISC(1)) / GRADED_IDCG, 12);
    expect(result.perTopic[0]?.ndcg?.expected).toBeCloseTo(0.31628, 5);
  });

  it('does not award 1.0 to a run that returned only the single best document', () => {
    const qrels = buildQrels(GRADED);
    const run = buildRun(ranked('1', ['d1']));
    const result = evaluateRun(run, qrels, { k: 10, unjudged: 'irrelevant' });

    expect(naiveNdcg([3])).toBe(1);
    expect(result.perTopic[0]?.ndcg?.expected).toBeCloseTo(3 / GRADED_IDCG, 12);
    expect(result.perTopic[0]?.ndcg?.expected).toBeLessThan(0.5);
  });

  it('awards exactly 1.0 only when the run reproduces the ideal ranking', () => {
    const qrels = buildQrels(GRADED);
    const run = buildRun(ranked('1', ['d1', 'd2', 'd3', 'd4', 'd5']));
    const result = evaluateRun(run, qrels, { k: 10, unjudged: 'irrelevant' });
    expect(result.perTopic[0]?.ndcg?.expected).toBeCloseTo(1, 12);
  });

  it('holds the ideal fixed when the run appends unjudged noise below the relevant hit', () => {
    const qrels = buildQrels(GRADED);
    const short = evaluateRun(buildRun(ranked('1', ['d3'])), qrels, {
      k: 10,
      unjudged: 'irrelevant',
    });
    const padded = evaluateRun(buildRun(ranked('1', ['d3', 'x1', 'x2', 'x3'])), qrels, {
      k: 10,
      unjudged: 'irrelevant',
    });
    expect(padded.perTopic[0]?.ndcg?.expected).toBeCloseTo(
      short.perTopic[0]?.ndcg?.expected as number,
      12,
    );
    // The naive form would move, because padding changes the ideal it builds from the run.
    expect(naiveNdcg([2, 0, 0, 0])).toBe(1);
  });

  it('truncates the ideal at the cutoff so nDCG at 1 can still reach 1.0', () => {
    const qrels = buildQrels(GRADED);
    const run = buildRun(ranked('1', ['d1', 'd2']));
    const atOne = evaluateRun(run, qrels, { k: 1, unjudged: 'irrelevant' });
    expect(atOne.perTopic[0]?.ndcg?.expected).toBeCloseTo(1, 12);
  });

  it('charges a run for relevant documents it never retrieved', () => {
    const qrels = buildQrels(GRADED);
    const complete = evaluateRun(buildRun(ranked('1', ['d1', 'd2', 'd3', 'd4'])), qrels, {
      k: 10,
      unjudged: 'irrelevant',
    });
    const partial = evaluateRun(buildRun(ranked('1', ['d1', 'd2'])), qrels, {
      k: 10,
      unjudged: 'irrelevant',
    });
    expect(complete.perTopic[0]?.recall?.expected).toBe(1);
    expect(partial.perTopic[0]?.recall?.expected).toBeCloseTo(2 / 4, 12);
    expect(partial.perTopic[0]?.ndcg?.expected).toBeLessThan(1);
  });

  it('uses the exponential gain when asked, and gets a different number', () => {
    const qrels = buildQrels(GRADED);
    const run = buildRun(ranked('1', ['d3', 'd1']));
    const linear = evaluateRun(run, qrels, { k: 10, unjudged: 'irrelevant', gain: 'linear' });
    const exponential = evaluateRun(run, qrels, {
      k: 10,
      unjudged: 'irrelevant',
      gain: 'exponential',
    });
    expect(exponential.perTopic[0]?.ndcg?.expected).not.toBeCloseTo(
      linear.perTopic[0]?.ndcg?.expected as number,
      6,
    );
    const expIdeal = 7 * DISC(1) + 7 * DISC(2) + 3 * DISC(3) + 1 * DISC(4);
    expect(exponential.perTopic[0]?.ndcg?.expected).toBeCloseTo(
      (3 * DISC(1) + 7 * DISC(2)) / expIdeal,
      12,
    );
  });

  it('reports nDCG as undefined, not zero, when the topic has no positive gain', () => {
    const qrels = buildQrels([
      { topic: '1', docId: 'a', gain: 1 },
      { topic: '2', docId: 'b', gain: 0 },
    ]);
    const run = buildRun([
      { topic: '1', docId: 'a', score: 2 },
      { topic: '2', docId: 'b', score: 2 },
    ]);
    const result = evaluateRun(run, qrels, { k: 10, unjudged: 'irrelevant' });
    const second = result.perTopic.find((t) => t.topic === '2');
    expect(second?.ndcg).toBeNull();
    expect(second?.recall).toBeNull();
    expect(second?.notes.join(' ')).toContain('undefined rather than 0');
    expect(result.denominators.ndcg).toBe(1);
    expect(result.denominators.precision).toBe(2);
  });
});

describe('ties are reported as bounds instead of guessed', () => {
  // One relevant document sits in a three way tie that the cutoff cuts in half.
  const qrels = buildQrels([
    { topic: '1', docId: 'top', gain: 0 },
    { topic: '1', docId: 'rel', gain: 1 },
    { topic: '1', docId: 'x', gain: 0 },
    { topic: '1', docId: 'y', gain: 0 },
  ]);
  const run = buildRun(tied('1', [['top'], ['rel', 'x', 'y']]));
  const result = evaluateRun(run, qrels, { k: 3, unjudged: 'irrelevant' });
  const topic = result.perTopic[0];

  it('spreads recall over the whole range the tiebreak can produce', () => {
    expect(topic?.recall?.expected).toBeCloseTo(2 / 3, 12);
    expect(topic?.recall?.min).toBe(0);
    expect(topic?.recall?.max).toBe(1);
  });

  it('computes the expected reciprocal rank in closed form over the tie', () => {
    // The relevant document lands at rank 2 with probability 1/3 and at rank 3 with
    // probability 1/3, and falls outside the cutoff otherwise.
    expect(topic?.reciprocalRank.expected).toBeCloseTo(1 / 3 / 2 + 1 / 3 / 3, 12);
    expect(topic?.reciprocalRank.min).toBe(0);
    expect(topic?.reciprocalRank.max).toBe(0.5);
  });

  it('bounds nDCG by the best and worst orders inside the tie', () => {
    const idcg = 1 * DISC(1);
    expect(topic?.ndcg?.max).toBeCloseTo(DISC(2) / idcg, 12);
    expect(topic?.ndcg?.min).toBe(0);
    expect(topic?.ndcg?.expected).toBeCloseTo(((DISC(2) + DISC(3)) / 3) * (1 / idcg), 12);
  });

  it('flags the topic as tie ambiguous', () => {
    expect(result.tieAmbiguousTopics).toEqual(['1']);
    expect(topic?.largestTieGroupInTopK).toBe(3);
    expect(topic?.tieGroupsInTopK).toBe(2);
  });

  it('collapses the band when the tie group holds documents of equal grade', () => {
    const flat = buildQrels([
      { topic: '1', docId: 'a', gain: 1 },
      { topic: '1', docId: 'b', gain: 1 },
      { topic: '1', docId: 'c', gain: 0 },
    ]);
    const flatRun = buildRun(tied('1', [['a', 'b'], ['c']]));
    const scored = evaluateRun(flatRun, flat, { k: 3, unjudged: 'irrelevant' });
    expect(scored.tieAmbiguousTopics).toEqual([]);
    expect(scored.perTopic[0]?.ndcg?.min).toBeCloseTo(scored.perTopic[0]?.ndcg?.max as number, 12);
  });

  it('does not let document naming decide the score', () => {
    // trec_eval breaks ties by document identifier descending, so renaming the documents moves
    // the relevant one and changes the reported number. Here the two runs score identically.
    const named = buildQrels([
      { topic: '1', docId: 'aaa', gain: 1 },
      { topic: '1', docId: 'bbb', gain: 0 },
    ]);
    const renamed = buildQrels([
      { topic: '1', docId: 'zzz', gain: 1 },
      { topic: '1', docId: 'yyy', gain: 0 },
    ]);
    const a = evaluateRun(buildRun(tied('1', [['aaa', 'bbb']])), named, {
      k: 2,
      unjudged: 'irrelevant',
    });
    const b = evaluateRun(buildRun(tied('1', [['zzz', 'yyy']])), renamed, {
      k: 2,
      unjudged: 'irrelevant',
    });
    expect(a.mean.reciprocalRank).toEqual(b.mean.reciprocalRank);
    expect(a.mean.reciprocalRank.expected).toBeCloseTo(0.75, 12);
    expect(a.mean.reciprocalRank.min).toBe(0.5);
    expect(a.mean.reciprocalRank.max).toBe(1);
  });

  it('gives the same answer whichever order the tied entries were supplied in', () => {
    const forward = evaluateRun(buildRun(tied('1', [['top'], ['rel', 'x', 'y']])), qrels, {
      k: 3,
      unjudged: 'irrelevant',
    });
    const shuffled = evaluateRun(buildRun(tied('1', [['top'], ['y', 'rel', 'x']])), qrels, {
      k: 3,
      unjudged: 'irrelevant',
    });
    expect(forward.perTopic[0]?.ndcg).toEqual(shuffled.perTopic[0]?.ndcg);
  });

  it('throws when the caller asked for tie stability and the run does not have it', () => {
    expect(
      codeOf(() => evaluateRun(run, qrels, { k: 3, unjudged: 'irrelevant', requireTieStability: 0 })),
    ).toBe('TIE_AMBIGUOUS');
  });

  it('accepts a run with no ties under the strictest stability requirement', () => {
    const clean = buildRun(ranked('1', ['rel', 'x', 'y']));
    const scored = evaluateRun(clean, qrels, {
      k: 3,
      unjudged: 'irrelevant',
      requireTieStability: 0,
    });
    expect(scored.perTopic[0]?.reciprocalRank.expected).toBe(1);
  });
});

describe('the unjudged policy changes the number and says so', () => {
  // The pool was built from the old system, so everything novel the new system finds is unjudged.
  const qrels = buildQrels([
    { topic: '1', docId: 'rel1', gain: 1 },
    { topic: '1', docId: 'rel2', gain: 1 },
    { topic: '1', docId: 'n1', gain: 0 },
    { topic: '1', docId: 'n2', gain: 0 },
    { topic: '1', docId: 'n3', gain: 0 },
  ]);
  const novel = buildRun(ranked('1', ['u1', 'rel1', 'u2', 'rel2', 'u3']));
  const pooled = buildRun(ranked('1', ['rel1', 'n1', 'rel2', 'n2', 'n3']));

  const novelIrrelevant = evaluateRun(novel, qrels, { k: 5, unjudged: 'irrelevant' });
  const novelCondensed = evaluateRun(novel, qrels, { k: 5, unjudged: 'condensed' });
  const pooledIrrelevant = evaluateRun(pooled, qrels, { k: 5, unjudged: 'irrelevant' });
  const pooledCondensed = evaluateRun(pooled, qrels, { k: 5, unjudged: 'condensed' });

  it('ranks the pooled system ahead when unjudged counts as irrelevant', () => {
    expect(novelIrrelevant.mean.ndcg.expected).toBeLessThan(pooledIrrelevant.mean.ndcg.expected);
    expect(novelIrrelevant.mean.ndcg.expected).toBeCloseTo(
      (1 * DISC(2) + 1 * DISC(4)) / (DISC(1) + DISC(2)),
      12,
    );
  });

  it('ranks the novel system ahead once unjudged documents are condensed out', () => {
    expect(novelCondensed.mean.ndcg.expected).toBeGreaterThan(pooledCondensed.mean.ndcg.expected);
    expect(novelCondensed.mean.ndcg.expected).toBeCloseTo(1, 12);
  });

  it('leaves the pooled system untouched by the policy, because it has nothing unjudged', () => {
    expect(pooledCondensed.mean.ndcg.expected).toBeCloseTo(
      pooledIrrelevant.mean.ndcg.expected,
      12,
    );
  });

  it('keeps the ideal DCG out of the condensing, so condensed nDCG stays capped at 1', () => {
    expect(novelCondensed.perTopic[0]?.ndcg?.expected).toBeLessThanOrEqual(1);
  });

  it('keeps the recall denominator out of the condensing', () => {
    // Both policies retrieve the same two relevant documents out of two judged relevant.
    expect(novelIrrelevant.mean.recall.expected).toBe(1);
    expect(novelCondensed.mean.recall.expected).toBe(1);
  });

  it('promotes the first relevant document under condensing, which lifts MRR', () => {
    expect(novelIrrelevant.mean.reciprocalRank.expected).toBeCloseTo(0.5, 12);
    expect(novelCondensed.mean.reciprocalRank.expected).toBe(1);
  });

  it('reports the judged fraction from the raw ranking under both policies', () => {
    // Under condensing every surviving document is judged by construction, so a judged fraction
    // measured after condensing would always be 1 and would hide the problem it is meant to show.
    expect(novelIrrelevant.mean.judgedAtK).toBeCloseTo(0.4, 12);
    expect(novelCondensed.mean.judgedAtK).toBeCloseTo(0.4, 12);
    expect(novelCondensed.perTopic[0]?.unjudgedInTopK).toBe(3);
    expect(pooledCondensed.mean.judgedAtK).toBe(1);
  });

  it('notes on the topic that the condensed score was measured on a shorter list', () => {
    expect(novelCondensed.perTopic[0]?.notes.join(' ')).toContain('condensed policy removed 3');
  });

  it('gives bpref the same value under either policy, since it ignores unjudged documents', () => {
    expect(novelIrrelevant.mean.bpref).toBe(novelCondensed.mean.bpref);
    expect(novelIrrelevant.mean.bpref).toBe(1);
    expect(pooledIrrelevant.mean.bpref).toBe(0.75);
  });

  it('reports bpref as undefined when no document was judged non relevant', () => {
    const allRelevant = buildQrels([
      { topic: '1', docId: 'a', gain: 1 },
      { topic: '1', docId: 'b', gain: 1 },
    ]);
    const result = evaluateRun(buildRun(ranked('1', ['a'])), allRelevant, {
      k: 5,
      unjudged: 'irrelevant',
    });
    expect(result.perTopic[0]?.bpref).toBeNull();
    expect(result.denominators.bpref).toBe(0);
  });
});

describe('denominators are explicit', () => {
  const qrels = buildQrels([
    { topic: '1', docId: 'a', gain: 1 },
    { topic: '2', docId: 'b', gain: 1 },
    { topic: '3', docId: 'c', gain: 1 },
  ]);
  const partial = buildRun([
    { topic: '1', docId: 'a', score: 5 },
    { topic: '2', docId: 'b', score: 5 },
  ]);

  it('refuses by default to decide what an unanswered topic is worth', () => {
    let message = '';
    try {
      evaluateRun(partial, qrels, { k: 10, unjudged: 'irrelevant' });
    } catch (error) {
      message = (error as Error).message;
    }
    expect(message).toContain("Set missingTopics to 'zero'");
  });

  it('charges the run for the empty result when asked to', () => {
    const result = evaluateRun(partial, qrels, {
      k: 10,
      unjudged: 'irrelevant',
      missingTopics: 'zero',
    });
    expect(result.denominators.ndcg).toBe(3);
    expect(result.mean.ndcg.expected).toBeCloseTo(2 / 3, 12);
    expect(result.topicsMissingFromRun).toEqual(['3']);
    expect(result.perTopic.find((t) => t.topic === '3')?.judgedAtK).toBeNull();
  });

  it('shrinks the denominator instead when asked to skip', () => {
    const result = evaluateRun(partial, qrels, {
      k: 10,
      unjudged: 'irrelevant',
      missingTopics: 'skip',
    });
    expect(result.denominators.ndcg).toBe(2);
    expect(result.mean.ndcg.expected).toBe(1);
    expect(result.topicsEvaluated).toEqual(['1', '2']);
  });

  it('refuses when skipping leaves nothing to average', () => {
    const elsewhere = buildQrels([{ topic: '9', docId: 'z', gain: 1 }]);
    const empty = buildRun([]);
    expect(
      codeOf(() =>
        evaluateRun(empty, elsewhere, { k: 10, unjudged: 'irrelevant', missingTopics: 'skip' }),
      ),
    ).toBe('EMPTY_TOPIC_SET');
  });

  it('averages the per topic minima into an achievable worst case', () => {
    const tieQrels = buildQrels([
      { topic: '1', docId: 'a', gain: 1 },
      { topic: '1', docId: 'b', gain: 0 },
      { topic: '2', docId: 'c', gain: 1 },
      { topic: '2', docId: 'd', gain: 0 },
    ]);
    const tieRun = buildRun([...tied('1', [['a', 'b']]), ...tied('2', [['c', 'd']])]);
    const result = evaluateRun(tieRun, tieQrels, { k: 2, unjudged: 'irrelevant' });
    expect(result.mean.reciprocalRank.min).toBe(0.5);
    expect(result.mean.reciprocalRank.max).toBe(1);
    expect(result.mean.reciprocalRank.expected).toBeCloseTo(0.75, 12);
  });

  it('divides precision by the cutoff rather than by the length of the run', () => {
    const result = evaluateRun(buildRun(ranked('1', ['a'])), qrels, {
      k: 10,
      unjudged: 'irrelevant',
      missingTopics: 'skip',
    });
    expect(result.perTopic[0]?.precision.expected).toBeCloseTo(0.1, 12);
    expect(result.perTopic[0]?.retrievedInTopK).toBe(1);
  });
});
