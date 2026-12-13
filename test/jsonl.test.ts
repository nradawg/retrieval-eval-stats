import { describe, expect, it } from 'vitest';
import {
  RetrievalEvalError,
  buildQrels,
  buildRun,
  evaluateRun,
  parseJsonlQrels,
  parseJsonlRun,
  parseTrecQrels,
  parseTrecRun,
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

function messageOf(fn: () => unknown): string {
  try {
    fn();
  } catch (error) {
    if (error instanceof RetrievalEvalError) return error.message;
    throw error;
  }
  throw new Error('expected the call to throw');
}

describe('parseJsonlQrels', () => {
  it('reads the native field names', () => {
    expect(parseJsonlQrels('{"topic":"1","docId":"a","gain":2}\n{"topic":"1","docId":"b","gain":0}\n')).toEqual([
      { topic: '1', docId: 'a', gain: 2 },
      { topic: '1', docId: 'b', gain: 0 },
    ]);
  });

  it('reads snake case and BEIR style field names', () => {
    expect(parseJsonlQrels('{"query_id":"q1","doc_id":"d1","relevance":3}')).toEqual([
      { topic: 'q1', docId: 'd1', gain: 3 },
    ]);
    expect(parseJsonlQrels('{"query-id":"q1","corpus-id":"d1","label":1}')).toEqual([
      { topic: 'q1', docId: 'd1', gain: 1 },
    ]);
  });

  it('turns integer identifiers into the string a TREC file would hold', () => {
    expect(parseJsonlQrels('{"qid":12,"docid":7,"rel":1}')).toEqual([{ topic: '12', docId: '7', gain: 1 }]);
  });

  it('tolerates blank lines and CRLF line endings', () => {
    expect(parseJsonlQrels('\r\n{"topic":"1","docId":"a","gain":1}\r\n\r\n')).toHaveLength(1);
  });

  it('refuses a run passed as the judgments', () => {
    const fn = () => parseJsonlQrels('{"query_id":"1","doc_id":"a","score":12.5}');
    expect(codeOf(fn)).toBe('PARSE_ERROR');
    expect(messageOf(fn)).toContain('shape of a run');
  });

  it('refuses a row with two names for the same column', () => {
    const fn = () => parseJsonlQrels('{"topic":"1","query_id":"2","docId":"a","gain":1}');
    expect(codeOf(fn)).toBe('PARSE_ERROR');
    expect(messageOf(fn)).toContain('topic and query_id');
  });

  it('names the line and the fields it did see when a column is missing', () => {
    const fn = () => parseJsonlQrels('{"topic":"1","docId":"a","gain":1}\n{"topic":"1","document":"b","gain":1}');
    expect(messageOf(fn)).toContain('Line 2');
    expect(messageOf(fn)).toContain('topic, document, gain');
  });

  it('refuses a quoted grade, a fractional identifier, invalid JSON, a non object and empty input', () => {
    expect(codeOf(() => parseJsonlQrels('{"topic":"1","docId":"a","gain":"1"}'))).toBe('PARSE_ERROR');
    expect(codeOf(() => parseJsonlQrels('{"topic":1.5,"docId":"a","gain":1}'))).toBe('PARSE_ERROR');
    expect(codeOf(() => parseJsonlQrels('{"topic":"1",'))).toBe('PARSE_ERROR');
    expect(codeOf(() => parseJsonlQrels('[{"topic":"1","docId":"a","gain":1}]'))).toBe('PARSE_ERROR');
    expect(codeOf(() => parseJsonlQrels('\n\n'))).toBe('PARSE_ERROR');
  });
});

describe('parseJsonlRun', () => {
  it('reads a run and ignores a rank field', () => {
    expect(parseJsonlRun('{"query_id":"1","doc_id":"a","score":0.5,"rank":9}')).toEqual([
      { topic: '1', docId: 'a', score: 0.5 },
    ]);
  });

  it('refuses a row without a score, with the line number', () => {
    const fn = () => parseJsonlRun('{"topic":"1","docId":"a","score":1}\n{"topic":"1","docId":"b"}');
    expect(codeOf(fn)).toBe('PARSE_ERROR');
    expect(messageOf(fn)).toContain('Line 2');
  });

  it('refuses a null score rather than reading it as zero', () => {
    expect(codeOf(() => parseJsonlRun('{"topic":"1","docId":"a","score":null}'))).toBe('PARSE_ERROR');
  });

  it('scores identically to the same data in TREC format', () => {
    const trecQrels = '1 0 a 2\n1 0 b 0\n1 0 c 1\n2 0 a 1\n2 0 d 0\n';
    const trecRun = '1 Q0 c 1 3 x\n1 Q0 z 2 2 x\n1 Q0 a 3 2 x\n2 Q0 d 1 9 x\n2 Q0 a 2 1 x\n';
    const jsonlQrels = [
      { query_id: 1, doc_id: 'a', relevance: 2 },
      { query_id: 1, doc_id: 'b', relevance: 0 },
      { query_id: 1, doc_id: 'c', relevance: 1 },
      { query_id: 2, doc_id: 'a', relevance: 1 },
      { query_id: 2, doc_id: 'd', relevance: 0 },
    ];
    const jsonlRun = [
      { query_id: 1, doc_id: 'c', score: 3 },
      { query_id: 1, doc_id: 'z', score: 2 },
      { query_id: 1, doc_id: 'a', score: 2 },
      { query_id: 2, doc_id: 'd', score: 9 },
      { query_id: 2, doc_id: 'a', score: 1 },
    ];
    const lines = (rows: object[]) => rows.map((row) => JSON.stringify(row)).join('\n');
    const options = { k: 3, unjudged: 'irrelevant' } as const;
    const fromTrec = evaluateRun(buildRun(parseTrecRun(trecRun)), buildQrels(parseTrecQrels(trecQrels)), options);
    const fromJsonl = evaluateRun(
      buildRun(parseJsonlRun(lines(jsonlRun))),
      buildQrels(parseJsonlQrels(lines(jsonlQrels))),
      options,
    );
    expect(fromJsonl.mean).toEqual(fromTrec.mean);
    expect(fromJsonl.tieAmbiguousTopics).toEqual(['1']);
  });
});
