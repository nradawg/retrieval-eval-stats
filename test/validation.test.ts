import { describe, expect, it } from 'vitest';
import {
  RetrievalEvalError,
  buildQrels,
  buildRun,
  evaluateRun,
  parseTrecQrels,
  parseTrecRun,
  type Judgment,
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

const OK: Judgment[] = [
  { topic: '1', docId: 'a', gain: 2 },
  { topic: '1', docId: 'b', gain: 0 },
];

describe('buildQrels refuses ambiguous judgments', () => {
  it('rejects an empty judgment list', () => {
    expect(codeOf(() => buildQrels([]))).toBe('EMPTY_JUDGMENTS');
  });

  it('rejects a duplicated document with conflicting gains', () => {
    const dup: Judgment[] = [
      { topic: '1', docId: 'a', gain: 2 },
      { topic: '1', docId: 'a', gain: 0 },
    ];
    expect(codeOf(() => buildQrels(dup))).toBe('DUPLICATE_JUDGMENT');
  });

  it('rejects a repeated document even when the two gains agree', () => {
    const dup: Judgment[] = [
      { topic: '1', docId: 'a', gain: 2 },
      { topic: '1', docId: 'a', gain: 2 },
    ];
    expect(codeOf(() => buildQrels(dup))).toBe('DUPLICATE_JUDGMENT');
  });

  it('allows the same document under two different topics', () => {
    const qrels = buildQrels([
      { topic: '1', docId: 'a', gain: 2 },
      { topic: '2', docId: 'a', gain: 1 },
    ]);
    expect(qrels.topics).toEqual(['1', '2']);
  });

  it('rejects the TREC -1 grade rather than guessing what it means', () => {
    const withUnusable: Judgment[] = [...OK, { topic: '1', docId: 'c', gain: -1 }];
    const error = codeOf(() => buildQrels(withUnusable));
    expect(error).toBe('NEGATIVE_GAIN');
  });

  it('names the -1 convention in the message so the caller knows what to do', () => {
    let message = '';
    try {
      buildQrels([{ topic: '1', docId: 'a', gain: -1 }]);
    } catch (error) {
      message = (error as Error).message;
    }
    expect(message).toContain('-1');
    expect(message).toContain('drop the rows');
  });

  it('rejects a NaN gain', () => {
    expect(codeOf(() => buildQrels([{ topic: '1', docId: 'a', gain: Number.NaN }]))).toBe(
      'INVALID_FIELD',
    );
  });

  it('rejects an empty document identifier', () => {
    expect(codeOf(() => buildQrels([{ topic: '1', docId: '', gain: 1 }]))).toBe('INVALID_FIELD');
  });

  it('rejects an identifier with surrounding whitespace, which never matches the run', () => {
    expect(codeOf(() => buildQrels([{ topic: '1', docId: 'a ', gain: 1 }]))).toBe('INVALID_FIELD');
  });

  it('rejects a judgment set in which nothing is relevant', () => {
    expect(
      codeOf(() =>
        buildQrels([
          { topic: '1', docId: 'a', gain: 0 },
          { topic: '1', docId: 'b', gain: 0 },
        ]),
      ),
    ).toBe('NO_RELEVANT_JUDGMENTS');
  });

  it('refuses the default threshold on a fractional grading scale', () => {
    const fractional: Judgment[] = [
      { topic: '1', docId: 'a', gain: 0.8 },
      { topic: '1', docId: 'b', gain: 0.2 },
    ];
    expect(codeOf(() => buildQrels(fractional))).toBe('AMBIGUOUS_THRESHOLD');
    expect(buildQrels(fractional, { relevantAtLeast: 0.5 }).topic('1')?.relevantCount).toBe(1);
  });

  it('rejects a threshold of zero, which would make every judged document relevant', () => {
    expect(codeOf(() => buildQrels(OK, { relevantAtLeast: 0 }))).toBe('INVALID_OPTION');
  });

  it('counts relevant and non relevant documents at the chosen threshold', () => {
    const qrels = buildQrels(
      [
        { topic: '1', docId: 'a', gain: 3 },
        { topic: '1', docId: 'b', gain: 1 },
        { topic: '1', docId: 'c', gain: 0 },
      ],
      { relevantAtLeast: 2 },
    );
    const topic = qrels.topic('1');
    expect(topic?.relevantCount).toBe(1);
    expect(topic?.nonRelevantCount).toBe(2);
    expect(topic?.idealGains).toEqual([3, 1, 0]);
  });

  it('builds the ideal ranking from every judged document, retrieved or not', () => {
    const qrels = buildQrels([
      { topic: '1', docId: 'a', gain: 1 },
      { topic: '1', docId: 'b', gain: 3 },
      { topic: '1', docId: 'c', gain: 2 },
    ]);
    expect(qrels.topic('1')?.idealGains).toEqual([3, 2, 1]);
    expect(qrels.judgedCount).toBe(3);
  });
});

describe('buildRun refuses ambiguous runs', () => {
  it('rejects the same document twice in one ranking', () => {
    expect(
      codeOf(() =>
        buildRun([
          { topic: '1', docId: 'a', score: 2 },
          { topic: '1', docId: 'a', score: 1 },
        ]),
      ),
    ).toBe('DUPLICATE_RUN_ENTRY');
  });

  it('rejects a NaN score instead of letting the sort place it arbitrarily', () => {
    expect(codeOf(() => buildRun([{ topic: '1', docId: 'a', score: Number.NaN }]))).toBe(
      'INVALID_SCORE',
    );
  });

  it('rejects an infinite score', () => {
    expect(codeOf(() => buildRun([{ topic: '1', docId: 'a', score: Infinity }]))).toBe(
      'INVALID_SCORE',
    );
  });

  it('groups equal scores into one tie group and records its start rank', () => {
    const run = buildRun([
      { topic: '1', docId: 'a', score: 5 },
      { topic: '1', docId: 'b', score: 3 },
      { topic: '1', docId: 'c', score: 3 },
      { topic: '1', docId: 'd', score: 1 },
    ]);
    const topic = run.topic('1');
    expect(topic?.groups.map((g) => g.startRank)).toEqual([1, 2, 4]);
    expect(topic?.groups[1]?.docIds).toEqual(['b', 'c']);
    expect(topic?.largestTieGroup).toBe(2);
  });

  it('does not treat nearly equal scores as a tie', () => {
    const run = buildRun([
      { topic: '1', docId: 'a', score: 0.30000000000000004 },
      { topic: '1', docId: 'b', score: 0.3 },
    ]);
    expect(run.topic('1')?.largestTieGroup).toBe(1);
  });

  it('produces the same grouping whatever order the entries arrive in', () => {
    const forward = buildRun([
      { topic: '1', docId: 'a', score: 2 },
      { topic: '1', docId: 'b', score: 2 },
      { topic: '1', docId: 'c', score: 1 },
    ]);
    const backward = buildRun([
      { topic: '1', docId: 'c', score: 1 },
      { topic: '1', docId: 'b', score: 2 },
      { topic: '1', docId: 'a', score: 2 },
    ]);
    expect(JSON.stringify(forward.topic('1'))).toBe(JSON.stringify(backward.topic('1')));
  });
});

describe('TREC file parsing', () => {
  it('parses a well formed qrels file', () => {
    const rows = parseTrecQrels('1 0 doc1 2\n1 0 doc2 0\n\n# comment\n2 0 doc3 1\n');
    expect(rows).toHaveLength(3);
    expect(rows[1]).toEqual({ topic: '1', docId: 'doc2', gain: 0 });
  });

  it('rejects a qrels line with the wrong number of columns', () => {
    expect(codeOf(() => parseTrecQrels('1 doc1 2\n'))).toBe('PARSE_ERROR');
  });

  it('rejects a qrels grade that is not a number', () => {
    expect(codeOf(() => parseTrecQrels('1 0 doc1 relevant\n'))).toBe('PARSE_ERROR');
  });

  it('rejects a qrels file with no judgment lines', () => {
    expect(codeOf(() => parseTrecQrels('# only a comment\n\n'))).toBe('PARSE_ERROR');
  });

  it('parses a well formed run file', () => {
    const rows = parseTrecRun('1 Q0 doc1 1 9.5 sys\n1 Q0 doc2 2 8.0 sys\n');
    expect(rows).toEqual([
      { topic: '1', docId: 'doc1', score: 9.5 },
      { topic: '1', docId: 'doc2', score: 8.0 },
    ]);
  });

  it('rejects a run whose rank column contradicts its score column', () => {
    const text = '1 Q0 doc1 1 8.0 sys\n1 Q0 doc2 2 9.5 sys\n';
    expect(codeOf(() => parseTrecRun(text))).toBe('RANK_SCORE_CONFLICT');
  });

  it('accepts equal scores at consecutive ranks, which is an honest tie', () => {
    const rows = parseTrecRun('1 Q0 doc1 1 8.0 sys\n1 Q0 doc2 2 8.0 sys\n');
    expect(rows).toHaveLength(2);
  });

  it('rejects a run line with the wrong number of columns', () => {
    expect(codeOf(() => parseTrecRun('1 Q0 doc1 1 9.5\n'))).toBe('PARSE_ERROR');
  });

  it('rejects a negative rank', () => {
    expect(codeOf(() => parseTrecRun('1 Q0 doc1 -1 9.5 sys\n'))).toBe('PARSE_ERROR');
  });
});

describe('evaluateRun option checks', () => {
  const qrels = buildQrels(OK);
  const run = buildRun([{ topic: '1', docId: 'a', score: 1 }]);

  it('rejects a fractional cutoff', () => {
    expect(codeOf(() => evaluateRun(run, qrels, { k: 2.5, unjudged: 'irrelevant' }))).toBe(
      'INVALID_OPTION',
    );
  });

  it('rejects a cutoff of zero', () => {
    expect(codeOf(() => evaluateRun(run, qrels, { k: 0, unjudged: 'irrelevant' }))).toBe(
      'INVALID_OPTION',
    );
  });

  it('refuses to pick an unjudged policy for the caller', () => {
    const options = { k: 10 } as unknown as { k: number; unjudged: 'irrelevant' };
    expect(codeOf(() => evaluateRun(run, qrels, options))).toBe('INVALID_OPTION');
  });

  it('explains in the message why there is no default unjudged policy', () => {
    let message = '';
    try {
      evaluateRun(run, qrels, { k: 10 } as unknown as { k: number; unjudged: 'irrelevant' });
    } catch (error) {
      message = (error as Error).message;
    }
    expect(message).toContain('opposite orders');
    expect(message).toContain('policySensitivity');
  });

  it('rejects an unknown gain function', () => {
    const options = { k: 10, unjudged: 'irrelevant', gain: 'log' } as unknown as {
      k: number;
      unjudged: 'irrelevant';
    };
    expect(codeOf(() => evaluateRun(run, qrels, options))).toBe('INVALID_OPTION');
  });

  it('rejects a run topic that the judgments never cover', () => {
    const stray = buildRun([{ topic: '99', docId: 'a', score: 1 }]);
    expect(codeOf(() => evaluateRun(stray, qrels, { k: 10, unjudged: 'irrelevant' }))).toBe(
      'UNKNOWN_TOPIC',
    );
  });
});
