import { describe, expect, it } from 'vitest';
import { runCli } from '../src/cli.js';
import { buildQrels, buildRun, parseTrecQrels, parseTrecRun, policySensitivity } from '../src/index.js';

const QRELS = 'examples/qrels.txt';
const POOLED = 'examples/pooled.run';
const NOVEL = 'examples/novel.jsonl';

function cli(argv: string[], files?: Record<string, string>) {
  let out = '';
  let err = '';
  const code = runCli(argv, {
    stdout: (text) => void (out += text),
    stderr: (text) => void (err += text),
    ...(files === undefined
      ? {}
      : {
          readFile: (path: string) => {
            const text = files[path];
            if (text === undefined) throw new Error(`ENOENT: ${path}`);
            return text;
          },
        }),
  });
  return { code, out, err, json: () => JSON.parse(out) };
}

describe('evaluate', () => {
  it('prints the means and denominators as JSON and leaves per topic results out by default', () => {
    const result = cli(['evaluate', '--qrels', QRELS, '--run', POOLED, '--k', '5', '--unjudged', 'irrelevant']);
    expect(result.code).toBe(0);
    expect(result.err).toBe('');
    const json = result.json();
    expect(json.mean.ndcg.expected).toBeCloseTo(0.9197, 4);
    expect(json.mean.bpref).toBeCloseTo(0.75, 10);
    expect(json.denominators.ndcg).toBe(8);
    expect(json.perTopic).toBeUndefined();
  });

  it('includes per topic results on request and accepts --name=value', () => {
    const result = cli(['evaluate', `--qrels=${QRELS}`, `--run=${NOVEL}`, '--k=5', '--unjudged=condensed', '--per-topic']);
    expect(result.code).toBe(0);
    expect(result.json().perTopic).toHaveLength(8);
    expect(result.json().mean.judgedAtK).toBeCloseTo(0.55, 10);
  });

  it('refuses to pick an unjudged policy', () => {
    const result = cli(['evaluate', '--qrels', QRELS, '--run', POOLED, '--k', '5']);
    expect(result.code).toBe(2);
    expect(result.out).toBe('');
    expect(result.err).toContain('--unjudged is required');
  });

  it('reports a library refusal with its code and exit code 2', () => {
    const files = { 'q.txt': '1 0 a 1\n2 0 b 1\n', 'r.txt': '1 Q0 a 1 1 x\n' };
    const result = cli(['evaluate', '--qrels', 'q.txt', '--run', 'r.txt', '--k', '3', '--unjudged', 'irrelevant'], files);
    expect(result.code).toBe(2);
    expect(result.err.startsWith('MISSING_TOPIC: ')).toBe(true);
    const zero = cli(
      ['evaluate', '--qrels', 'q.txt', '--run', 'r.txt', '--k', '3', '--unjudged', 'irrelevant', '--missing-topics', 'zero'],
      files,
    );
    expect(zero.code).toBe(0);
    expect(zero.json().mean.recall.expected).toBe(0.5);
  });

  it('reads JSON Lines by extension or when told to, and passes the threshold through', () => {
    const files = {
      'q.jsonl': '{"query_id":"1","doc_id":"a","relevance":1}\n{"query_id":"1","doc_id":"b","relevance":2}\n',
      'r.out': '{"query_id":"1","doc_id":"a","score":2}\n{"query_id":"1","doc_id":"b","score":1}\n',
    };
    const args = ['evaluate', '--qrels', 'q.jsonl', '--run', 'r.out', '--k', '2', '--unjudged', 'irrelevant'];
    expect(cli(args, files).code).toBe(2); // r.out is read as TREC under auto
    const result = cli([...args, '--format', 'jsonl', '--relevant-at-least', '2'], files);
    expect(result.code).toBe(0);
    expect(result.json().relevantAtLeast).toBe(2);
    expect(result.json().mean.reciprocalRank.expected).toBe(0.5);
  });

  it('refuses unknown, repeated, misplaced and malformed options', () => {
    const base = ['evaluate', '--qrels', QRELS, '--run', POOLED, '--unjudged', 'irrelevant'];
    expect(cli([...base, '--k', '5', '--cutoff', '3']).err).toContain('Unknown option --cutoff');
    expect(cli([...base, '--k', '5', '--k', '10']).err).toContain('given twice');
    expect(cli([...base, '--k', '5', '--baseline', POOLED]).err).toContain('does not apply to evaluate');
    expect(cli([...base, '--k', 'ten']).err).toContain('not a number');
    expect(cli(base).err).toContain('--k is required');
    expect(cli([...base, '--k', '5', '--unjudged']).code).toBe(2);
    expect(cli(['score', '--k', '5']).err).toContain('Unknown command');
    expect(cli([]).code).toBe(2);
    expect(cli(['--help']).code).toBe(0);
  });

  it('reports an unreadable file as exit code 2', () => {
    const result = cli(['evaluate', '--qrels', 'nope.txt', '--run', POOLED, '--k', '5', '--unjudged', 'irrelevant']);
    expect(result.code).toBe(2);
    expect(result.err).toContain('nope.txt');
  });
});

describe('compare', () => {
  const pair = ['compare', '--qrels', QRELS, '--run', NOVEL, '--baseline', POOLED, '--k', '5'];

  it('scores both unjudged policies when none is given and reports that they disagree', () => {
    const result = cli(pair);
    expect(result.code).toBe(0);
    const json = result.json();
    expect(json.verdict).toBe('inconclusive');
    expect(json.policies.irrelevant.difference).toBeLessThan(0);
    expect(json.policies.condensed.difference).toBeGreaterThan(0);
    expect(json.policies.irrelevant.judgedAtK).toEqual({ candidate: 0.55, baseline: 1 });
    expect(json.failed).toBeUndefined();
  });

  it('trips the gate with exit code 1 on a significant regression', () => {
    const result = cli([...pair, '--unjudged', 'irrelevant', '--fail-on', 'regression']);
    expect(result.code).toBe(1);
    expect(result.json().failed).toBe(true);
    expect(result.json().policies.condensed).toBeUndefined();
    expect(result.json().verdict).toBeUndefined();
  });

  it('does not trip the regression gate when the candidate is ahead', () => {
    const result = cli([...pair, '--unjudged', 'condensed', '--fail-on', 'regression']);
    expect(result.code).toBe(0);
    expect(result.json().failed).toBe(false);
  });

  it('does not trip any gate when a run is compared with itself', () => {
    const result = cli(['compare', '--qrels', QRELS, '--run', POOLED, '--baseline', POOLED, '--k', '5', '--fail-on', 'inconclusive']);
    expect(result.code).toBe(0);
    expect(result.json().verdict).toBe('agree');
    expect(result.json().regression).toBe(false);
  });

  it('trips the inconclusive gate when the policies disagree, and refuses it next to --unjudged', () => {
    expect(cli([...pair, '--fail-on', 'inconclusive']).code).toBe(1);
    const refused = cli([...pair, '--fail-on', 'inconclusive', '--unjudged', 'irrelevant']);
    expect(refused.code).toBe(2);
    expect(refused.err).toContain('cannot be combined');
  });

  it('requires a baseline', () => {
    const result = cli(['compare', '--qrels', QRELS, '--run', NOVEL, '--k', '5']);
    expect(result.code).toBe(2);
    expect(result.err).toContain('--baseline is required');
  });
});

describe('policySensitivity explanation', () => {
  const qrels = buildQrels(parseTrecQrels('1 0 r 1\n1 0 n 0\n2 0 r 1\n2 0 n 0\n'));
  const pooled = buildRun(parseTrecRun('1 Q0 n 1 2 p\n1 Q0 r 2 1 p\n2 Q0 n 1 2 p\n2 Q0 r 2 1 p\n'));
  const novel = buildRun(parseTrecRun('1 Q0 u1 1 3 v\n1 Q0 u2 2 2 v\n1 Q0 r 3 1 v\n2 Q0 u1 1 3 v\n2 Q0 u2 2 2 v\n2 Q0 r 3 1 v\n'));

  it('says trails when the first run is behind under the irrelevant policy', () => {
    const check = policySensitivity(novel, pooled, qrels, { k: 3, metric: 'ndcg' });
    expect(check.signFlips).toBe(true);
    expect(check.irrelevant.meanDifference).toBeLessThan(0);
    expect(check.explanation).toContain("'irrelevant' policy the first run trails by 0.1309");
    expect(check.explanation).toContain("'condensed' policy it leads by 0.3691");
    expect(check.explanation).not.toContain('-');
  });

  it('says leads when the runs are passed the other way round', () => {
    const check = policySensitivity(pooled, novel, qrels, { k: 3, metric: 'ndcg' });
    expect(check.explanation).toContain("'irrelevant' policy the first run leads by 0.1309");
    expect(check.explanation).toContain("'condensed' policy it trails by 0.3691");
  });
});
