import { describe, expect, it } from 'vitest';
import {
  RetrievalEvalError,
  buildQrels,
  buildRun,
  compareRuns,
  pairedBootstrap,
  pairedRandomizationTest,
  policySensitivity,
  type Judgment,
  type PairedObservation,
  type RunEntry,
} from '../src/index.js';

function codeOf(fn: () => unknown): string {
  try {
    fn();
  } catch (error) {
    if (error instanceof RetrievalEvalError) return error.code;
    throw error;
  }
  throw new Error('expected the call to throw');
}

function ranked(topic: string, docIds: readonly string[]): RunEntry[] {
  return docIds.map((docId, i) => ({ topic, docId, score: 1000 - i }));
}

const DISC = (rank: number) => 1 / Math.log2(rank + 1);

describe('paired randomization test', () => {
  it('enumerates the whole null distribution for a small topic set', () => {
    const pairs: PairedObservation[] = [
      { topic: 'a', a: 2, b: 1 },
      { topic: 'b', a: 2, b: 1 },
    ];
    const result = pairedRandomizationTest(pairs);
    expect(result.method).toBe('exact-randomization');
    expect(result.iterations).toBe(4);
    expect(result.seed).toBeNull();
    // Two of the four sign assignments produce a mean as extreme as the observed one.
    expect(result.pValue).toBe(0.5);
  });

  it('can never call a single topic significant', () => {
    const result = pairedRandomizationTest([{ topic: 'a', a: 1, b: 0 }]);
    expect(result.n).toBe(1);
    expect(result.pValue).toBe(1);
  });

  it('returns p equal to 1 when every difference is zero', () => {
    const pairs: PairedObservation[] = [
      { topic: 'a', a: 0.5, b: 0.5 },
      { topic: 'b', a: 0.25, b: 0.25 },
      { topic: 'c', a: 0.75, b: 0.75 },
    ];
    const result = pairedRandomizationTest(pairs);
    expect(result.meanDifference).toBe(0);
    expect(result.pValue).toBe(1);
    expect(result.zeroDifferenceTopics).toBe(3);
  });

  it('finds a consistent advantage across many topics significant', () => {
    const pairs: PairedObservation[] = [];
    for (let i = 0; i < 10; i++) pairs.push({ topic: `t${i}`, a: 0.6 + i / 100, b: 0.5 + i / 100 });
    const result = pairedRandomizationTest(pairs);
    expect(result.pValue).toBeCloseTo(2 / 1024, 12);
  });

  it('switches to sampling above the exact limit and stays reproducible', () => {
    const pairs: PairedObservation[] = [];
    for (let i = 0; i < 12; i++) pairs.push({ topic: `t${i}`, a: 0.6, b: 0.5 + (i % 3) / 50 });
    const first = pairedRandomizationTest(pairs, { exactBelow: 4, iterations: 4000, seed: 7 });
    const second = pairedRandomizationTest(pairs, { exactBelow: 4, iterations: 4000, seed: 7 });
    expect(first.method).toBe('sampled-randomization');
    expect(first.pValue).toBe(second.pValue);
    expect(first.seed).toBe(7);
  });

  it('samples close to the exact answer', () => {
    const pairs: PairedObservation[] = [];
    for (let i = 0; i < 12; i++) pairs.push({ topic: `t${i}`, a: 0.6, b: 0.5 + (i % 3) / 50 });
    const exact = pairedRandomizationTest(pairs);
    const sampled = pairedRandomizationTest(pairs, { exactBelow: 4, iterations: 20000, seed: 11 });
    expect(sampled.pValue).toBeCloseTo(exact.pValue, 2);
  });

  it('never reports a sampled p value of exactly zero', () => {
    const pairs: PairedObservation[] = [];
    for (let i = 0; i < 30; i++) pairs.push({ topic: `t${i}`, a: 1, b: 0 });
    const result = pairedRandomizationTest(pairs, { iterations: 1000, seed: 3 });
    expect(result.pValue).toBeGreaterThan(0);
    expect(result.pValue).toBeCloseTo(1 / 1001, 12);
  });

  it('rejects an empty set of pairs', () => {
    expect(codeOf(() => pairedRandomizationTest([]))).toBe('EMPTY_TOPIC_SET');
  });

  it('rejects a duplicated topic, which would narrow the null distribution', () => {
    const pairs: PairedObservation[] = [
      { topic: 'a', a: 1, b: 0 },
      { topic: 'a', a: 1, b: 0 },
    ];
    expect(codeOf(() => pairedRandomizationTest(pairs))).toBe('TOPIC_SET_MISMATCH');
  });

  it('rejects a NaN score rather than returning a NaN p value', () => {
    const pairs: PairedObservation[] = [{ topic: 'a', a: Number.NaN, b: 0 }];
    expect(codeOf(() => pairedRandomizationTest(pairs))).toBe('NON_FINITE_MEASUREMENT');
  });
});

describe('paired bootstrap', () => {
  const pairs: PairedObservation[] = [];
  for (let i = 0; i < 15; i++) pairs.push({ topic: `t${i}`, a: 0.6 + (i % 4) / 100, b: 0.5 });

  it('brackets the observed difference with its confidence interval', () => {
    const result = pairedBootstrap(pairs, { iterations: 2000, seed: 5 });
    expect(result.lower).toBeLessThanOrEqual(result.meanDifference);
    expect(result.upper).toBeGreaterThanOrEqual(result.meanDifference);
    expect(result.confidence).toBe(0.95);
  });

  it('is reproducible for a given seed and moves for another', () => {
    const a = pairedBootstrap(pairs, { iterations: 2000, seed: 5 });
    const b = pairedBootstrap(pairs, { iterations: 2000, seed: 5 });
    const c = pairedBootstrap(pairs, { iterations: 2000, seed: 6 });
    expect(a.lower).toBe(b.lower);
    expect(a.upper).toBe(b.upper);
    expect(Number.isFinite(c.lower)).toBe(true);
    expect(c.meanDifference).toBe(a.meanDifference);
  });

  it('rejects a confidence level given as a percentage', () => {
    expect(codeOf(() => pairedBootstrap(pairs, { confidence: 95 }))).toBe('INVALID_OPTION');
  });

  it('agrees with the randomization test about a clear difference', () => {
    const boot = pairedBootstrap(pairs, { iterations: 4000, seed: 5 });
    const rand = pairedRandomizationTest(pairs);
    expect(boot.pValue).toBeLessThan(0.05);
    expect(rand.pValue).toBeLessThan(0.05);
  });
});

/**
 * Six topics where the newer system finds documents the pool never covered, and two topics where
 * the two systems return identical rankings.
 */
function poolBiasFixture() {
  const judgments: Judgment[] = [];
  const novelRows: RunEntry[] = [];
  const pooledRows: RunEntry[] = [];
  for (let i = 1; i <= 8; i++) {
    const topic = `t${i}`;
    judgments.push(
      { topic, docId: 'rel1', gain: 1 },
      { topic, docId: 'rel2', gain: 1 },
      { topic, docId: 'n1', gain: 0 },
      { topic, docId: 'n2', gain: 0 },
      { topic, docId: 'n3', gain: 0 },
    );
    const pooled = ['rel1', 'n1', 'rel2', 'n2', 'n3'];
    pooledRows.push(...ranked(topic, pooled));
    novelRows.push(
      ...ranked(topic, i <= 6 ? ['u1', 'rel1', 'u2', 'rel2', 'u3'] : pooled),
    );
  }
  return {
    qrels: buildQrels(judgments),
    novel: buildRun(novelRows),
    pooled: buildRun(pooledRows),
  };
}

describe('the unjudged policy can flip the conclusion', () => {
  const { qrels, novel, pooled } = poolBiasFixture();
  const idcg = DISC(1) + DISC(2);
  const novelIrrelevant = (DISC(2) + DISC(4)) / idcg;
  const pooledScore = (DISC(1) + DISC(3)) / idcg;

  it('finds the pooled system significantly ahead when unjudged means irrelevant', () => {
    const result = compareRuns(novel, pooled, qrels, { k: 5, unjudged: 'irrelevant' });
    expect(result.meanA).toBeCloseTo((6 * novelIrrelevant + 2 * pooledScore) / 8, 12);
    expect(result.meanDifference).toBeCloseTo((6 * (novelIrrelevant - pooledScore)) / 8, 12);
    expect(result.meanDifference).toBeLessThan(0);
    expect(result.test.pValue).toBeCloseTo(8 / 256, 12);
    expect(result.significant).toBe(true);
  });

  it('finds the novel system significantly ahead once unjudged documents are condensed out', () => {
    const result = compareRuns(novel, pooled, qrels, { k: 5, unjudged: 'condensed' });
    expect(result.meanDifference).toBeCloseTo((6 * (1 - pooledScore)) / 8, 12);
    expect(result.meanDifference).toBeGreaterThan(0);
    expect(result.significant).toBe(true);
  });

  it('reports the flip instead of letting the caller pick the flattering policy', () => {
    const sensitivity = policySensitivity(novel, pooled, qrels, { k: 5 });
    expect(sensitivity.signFlips).toBe(true);
    expect(sensitivity.verdictFlips).toBe(true);
    expect(sensitivity.verdict).toBe('inconclusive');
    expect(sensitivity.explanation).toContain('not the retrieval');
    expect(sensitivity.meanJudgedAtK).toBeCloseTo((0.55 + 1) / 2, 12);
  });

  it('agrees with itself when both systems are fully covered by the pool', () => {
    const covered = buildRun(
      qrels.topics.flatMap((topic) => ranked(topic, ['n1', 'rel1', 'n2', 'rel2', 'n3'])),
    );
    const sensitivity = policySensitivity(pooled, covered, qrels, { k: 5 });
    expect(sensitivity.signFlips).toBe(false);
    expect(sensitivity.verdictFlips).toBe(false);
    expect(sensitivity.verdict).toBe('agree');
    expect(sensitivity.explanation).toContain('Both policies agree');
  });

  it('reports bpref, which does not move with the policy, alongside the flip', () => {
    const underIrrelevant = compareRuns(novel, pooled, qrels, {
      k: 5,
      unjudged: 'irrelevant',
      metric: 'bpref',
    });
    const underCondensed = compareRuns(novel, pooled, qrels, {
      k: 5,
      unjudged: 'condensed',
      metric: 'bpref',
    });
    expect(underIrrelevant.meanDifference).toBeCloseTo(underCondensed.meanDifference, 12);
    expect(underIrrelevant.meanDifference).toBeGreaterThan(0);
  });
});

describe('compareRuns keeps the pairing honest', () => {
  const qrels = buildQrels([
    { topic: '1', docId: 'a', gain: 1 },
    { topic: '1', docId: 'b', gain: 0 },
    { topic: '2', docId: 'c', gain: 1 },
    { topic: '2', docId: 'd', gain: 0 },
    { topic: '3', docId: 'e', gain: 1 },
    { topic: '3', docId: 'f', gain: 0 },
  ]);

  it('refuses to pair runs that answered different topics', () => {
    const first = buildRun([...ranked('1', ['a']), ...ranked('2', ['c'])]);
    const second = buildRun([...ranked('2', ['c']), ...ranked('3', ['e'])]);
    expect(
      codeOf(() =>
        compareRuns(first, second, qrels, {
          k: 10,
          unjudged: 'irrelevant',
          missingTopics: 'skip',
        }),
      ),
    ).toBe('TOPIC_SET_MISMATCH');
  });

  it('rejects an alpha given as a percentage', () => {
    const run = buildRun([...ranked('1', ['a']), ...ranked('2', ['c']), ...ranked('3', ['e'])]);
    expect(codeOf(() => compareRuns(run, run, qrels, { k: 10, unjudged: 'irrelevant', alpha: 5 }))).toBe(
      'INVALID_OPTION',
    );
  });

  it('reports a zero difference when a run is compared with itself', () => {
    const run = buildRun([...ranked('1', ['a']), ...ranked('2', ['c']), ...ranked('3', ['e'])]);
    const result = compareRuns(run, run, qrels, { k: 10, unjudged: 'irrelevant' });
    expect(result.meanDifference).toBe(0);
    expect(result.test.pValue).toBe(1);
    expect(result.significant).toBe(false);
    // A difference of exactly zero has no sign to preserve, so it is never called tie robust.
    expect(result.tieRobust).toBe(false);
  });

  it('calls a difference tie robust when neither run has ties', () => {
    const better = buildRun([
      ...ranked('1', ['a', 'b']),
      ...ranked('2', ['c', 'd']),
      ...ranked('3', ['e', 'f']),
    ]);
    const worse = buildRun([
      ...ranked('1', ['b', 'a']),
      ...ranked('2', ['d', 'c']),
      ...ranked('3', ['f', 'e']),
    ]);
    const result = compareRuns(better, worse, qrels, {
      k: 10,
      unjudged: 'irrelevant',
      metric: 'reciprocalRank',
    });
    expect(result.meanDifference).toBeCloseTo(0.5, 12);
    expect(result.tieRobust).toBe(true);
    expect(result.worstCaseDifference).toBeCloseTo(0.5, 12);
    expect(result.bestCaseDifference).toBeCloseTo(0.5, 12);
  });

  it('withholds tie robustness when the tiebreak could erase the lead', () => {
    // The first run only leads on average, because its relevant document shares a score with a
    // non relevant one. An adversarial tiebreak makes the two runs identical.
    const tiedRun = buildRun([
      { topic: '1', docId: 'a', score: 5 },
      { topic: '1', docId: 'b', score: 5 },
      { topic: '2', docId: 'c', score: 5 },
      { topic: '2', docId: 'd', score: 5 },
      { topic: '3', docId: 'e', score: 5 },
      { topic: '3', docId: 'f', score: 5 },
    ]);
    const worse = buildRun([
      ...ranked('1', ['b', 'a']),
      ...ranked('2', ['d', 'c']),
      ...ranked('3', ['f', 'e']),
    ]);
    const result = compareRuns(tiedRun, worse, qrels, {
      k: 10,
      unjudged: 'irrelevant',
      metric: 'reciprocalRank',
    });
    expect(result.meanDifference).toBeCloseTo(0.25, 12);
    expect(result.worstCaseDifference).toBeCloseTo(0, 12);
    expect(result.tieRobust).toBe(false);
  });

  it('refuses to compare on a metric that is undefined for every topic', () => {
    const allRelevant = buildQrels([
      { topic: '1', docId: 'a', gain: 1 },
      { topic: '1', docId: 'b', gain: 1 },
    ]);
    const run = buildRun(ranked('1', ['a', 'b']));
    expect(
      codeOf(() =>
        compareRuns(run, run, allRelevant, { k: 10, unjudged: 'irrelevant', metric: 'bpref' }),
      ),
    ).toBe('EMPTY_TOPIC_SET');
  });

  it('carries both evaluations so the reader can see the denominators', () => {
    const run = buildRun([...ranked('1', ['a']), ...ranked('2', ['c']), ...ranked('3', ['e'])]);
    const result = compareRuns(run, run, qrels, { k: 10, unjudged: 'irrelevant' });
    expect(result.evaluationA.denominators.ndcg).toBe(3);
    expect(result.evaluationB.topicsEvaluated).toEqual(['1', '2', '3']);
    expect(result.topics).toEqual(['1', '2', '3']);
  });
});
