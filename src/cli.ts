import { readFileSync } from 'node:fs';
import { RetrievalEvalError } from './errors.js';
import { parseJsonlQrels, parseJsonlRun } from './jsonl.js';
import { evaluateRun, type GainFunction, type MissingTopicPolicy, type UnjudgedPolicy } from './metrics.js';
import { buildQrels, parseTrecQrels, type Qrels } from './qrels.js';
import { buildRun, parseTrecRun, type Run } from './run.js';
import {
  compareRuns,
  policySensitivity,
  type ComparableMetric,
  type CompareOptions,
  type RunComparison,
} from './significance.js';

/** Everything the command line touches, so the tests can drive it without a process or a disk. */
export interface CliIo {
  readFile(path: string): string;
  stdout(text: string): void;
  stderr(text: string): void;
}

/** 0 the command ran and no gate tripped, 1 a `--fail-on` gate tripped, 2 the input was refused. */
export type CliExitCode = 0 | 1 | 2;

export const CLI_USAGE = `retrieval-eval-stats <command> [options]

Commands
  evaluate   Score one run against the judgments.
  compare    Paired comparison of a candidate run against a baseline run.

Options for both
  --qrels <path>            Judgments. TREC four column text, or JSON Lines.
  --run <path>              The run to score, or the candidate for compare. TREC six column or JSON Lines.
  --k <n>                   Cutoff. Required.
  --format <auto|trec|jsonl>  Default auto: .jsonl and .ndjson are JSON Lines, anything else is TREC.
  --gain <linear|exponential>
  --missing-topics <error|zero|skip>
  --relevant-at-least <n>   Grade at which a document counts as relevant.

evaluate
  --unjudged <irrelevant|condensed>   Required, there is no default.
  --per-topic               Include the per topic results in the output.

compare
  --baseline <path>         The run to compare against.
  --metric <ndcg|recall|reciprocalRank|precision|bpref>   Default ndcg.
  --unjudged <irrelevant|condensed>   Left out, both policies are scored and the verdict says whether they agree.
  --alpha <p>               Default 0.05.
  --seed <n>                Seed for the sampled randomization test above 20 topics.
  --fail-on <regression|inconclusive>
                            regression: exit 1 when the candidate is significantly worse under any scored policy.
                            inconclusive: also exit 1 when the two unjudged policies disagree.

Output is one JSON document on stdout. Exit code 0 is a clean run, 1 is a tripped gate, 2 is refused input.
`;

class UsageError extends Error {}

const FLAGS = new Set(['per-topic', 'help']);
const VALUED = new Set([
  'qrels', 'run', 'baseline', 'k', 'format', 'gain', 'missing-topics', 'relevant-at-least',
  'unjudged', 'metric', 'alpha', 'seed', 'fail-on',
]);

function parseArgs(argv: readonly string[]): { command: string | undefined; opts: Map<string, string> } {
  const opts = new Map<string, string>();
  let command: string | undefined;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i] as string;
    if (!arg.startsWith('--')) {
      if (command !== undefined) throw new UsageError(`Unexpected argument ${JSON.stringify(arg)}.`);
      command = arg;
      continue;
    }
    const eq = arg.indexOf('=');
    const name = eq === -1 ? arg.slice(2) : arg.slice(2, eq);
    if (opts.has(name)) throw new UsageError(`--${name} was given twice.`);
    if (FLAGS.has(name)) {
      if (eq !== -1) throw new UsageError(`--${name} does not take a value.`);
      opts.set(name, 'true');
    } else if (VALUED.has(name)) {
      const value = eq === -1 ? argv[++i] : arg.slice(eq + 1);
      if (value === undefined || value.length === 0) throw new UsageError(`--${name} needs a value.`);
      opts.set(name, value);
    } else {
      throw new UsageError(`Unknown option --${name}.`);
    }
  }
  return { command, opts };
}

function required(opts: Map<string, string>, name: string): string {
  const value = opts.get(name);
  if (value === undefined) throw new UsageError(`--${name} is required.`);
  return value;
}

function oneOf<T extends string>(opts: Map<string, string>, name: string, allowed: readonly T[]): T | undefined {
  const value = opts.get(name);
  if (value === undefined) return undefined;
  if (!(allowed as readonly string[]).includes(value)) {
    throw new UsageError(`--${name} was ${JSON.stringify(value)}. It has to be one of ${allowed.join(', ')}.`);
  }
  return value as T;
}

function numberOpt(opts: Map<string, string>, name: string): number | undefined {
  const value = opts.get(name);
  if (value === undefined) return undefined;
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) throw new UsageError(`--${name} was ${JSON.stringify(value)}, which is not a number.`);
  return parsed;
}

function isJsonl(path: string, format: 'auto' | 'trec' | 'jsonl'): boolean {
  if (format !== 'auto') return format === 'jsonl';
  return /\.(jsonl|ndjson)$/i.test(path);
}

function only(opts: Map<string, string>, command: string, allowed: readonly string[]): void {
  for (const name of opts.keys()) {
    if (!allowed.includes(name)) throw new UsageError(`--${name} does not apply to ${command}.`);
  }
}

const SHARED = ['qrels', 'run', 'k', 'format', 'gain', 'missing-topics', 'relevant-at-least', 'unjudged'];
const UNJUDGED = ['irrelevant', 'condensed'] as const;

function summarize(c: RunComparison) {
  return {
    candidate: c.meanA,
    baseline: c.meanB,
    difference: c.meanDifference,
    pValue: c.test.pValue,
    method: c.test.method,
    topics: c.test.n,
    significant: c.significant,
    tieRobust: c.tieRobust,
    worstCaseDifference: c.worstCaseDifference,
    bestCaseDifference: c.bestCaseDifference,
    judgedAtK: { candidate: c.evaluationA.mean.judgedAtK, baseline: c.evaluationB.mean.judgedAtK },
  };
}

function execute(argv: readonly string[], io: CliIo): CliExitCode {
  const { command, opts } = parseArgs(argv);
  if (opts.has('help') || command === undefined) {
    io.stdout(CLI_USAGE);
    return command === undefined && !opts.has('help') ? 2 : 0;
  }
  if (command !== 'evaluate' && command !== 'compare') {
    throw new UsageError(`Unknown command ${JSON.stringify(command)}. The commands are evaluate and compare.`);
  }

  const format = oneOf(opts, 'format', ['auto', 'trec', 'jsonl'] as const) ?? 'auto';
  const loadRun = (path: string): Run => {
    const text = io.readFile(path);
    return buildRun(isJsonl(path, format) ? parseJsonlRun(text) : parseTrecRun(text));
  };
  const loadQrels = (path: string): Qrels => {
    const text = io.readFile(path);
    const threshold = numberOpt(opts, 'relevant-at-least');
    return buildQrels(
      isJsonl(path, format) ? parseJsonlQrels(text) : parseTrecQrels(text),
      threshold === undefined ? {} : { relevantAtLeast: threshold },
    );
  };

  const k = numberOpt(opts, 'k');
  if (k === undefined) throw new UsageError('--k is required. A cutoff nobody chose is not a cutoff.');
  const gain = oneOf<GainFunction>(opts, 'gain', ['linear', 'exponential']);
  const missingTopics = oneOf<MissingTopicPolicy>(opts, 'missing-topics', ['error', 'zero', 'skip']);
  const unjudged = oneOf<UnjudgedPolicy>(opts, 'unjudged', UNJUDGED);
  const base = {
    k,
    ...(gain === undefined ? {} : { gain }),
    ...(missingTopics === undefined ? {} : { missingTopics }),
  };

  if (command === 'evaluate') {
    only(opts, command, [...SHARED, 'per-topic']);
    if (unjudged === undefined) {
      throw new UsageError(
        '--unjudged is required for evaluate and has no default. Pass irrelevant to score unjudged documents ' +
          'as gain 0, or condensed to remove them before ranks are assigned.',
      );
    }
    const qrels = loadQrels(required(opts, 'qrels'));
    const run = loadRun(required(opts, 'run'));
    const { perTopic, ...rest } = evaluateRun(run, qrels, { ...base, unjudged });
    io.stdout(JSON.stringify({ command, ...rest, ...(opts.has('per-topic') ? { perTopic } : {}) }, null, 2) + '\n');
    return 0;
  }

  only(opts, command, [...SHARED, 'baseline', 'metric', 'alpha', 'seed', 'fail-on']);
  const metric =
    oneOf<ComparableMetric>(opts, 'metric', ['ndcg', 'recall', 'reciprocalRank', 'precision', 'bpref']) ?? 'ndcg';
  const failOn = oneOf(opts, 'fail-on', ['regression', 'inconclusive'] as const);
  if (failOn === 'inconclusive' && unjudged !== undefined) {
    throw new UsageError(
      '--fail-on inconclusive compares the two unjudged policies, so it cannot be combined with --unjudged. ' +
        'Drop --unjudged to score both.',
    );
  }
  const alpha = numberOpt(opts, 'alpha');
  const seed = numberOpt(opts, 'seed');
  const qrels = loadQrels(required(opts, 'qrels'));
  const candidate = loadRun(required(opts, 'run'));
  const baseline = loadRun(required(opts, 'baseline'));
  const options: Omit<CompareOptions, 'unjudged'> = {
    ...base,
    metric,
    ...(alpha === undefined ? {} : { alpha }),
    ...(seed === undefined ? {} : { test: { seed } }),
  };

  const policies: Partial<Record<UnjudgedPolicy, ReturnType<typeof summarize>>> = {};
  const scored: RunComparison[] = [];
  let verdict: string | undefined;
  let explanation: string | undefined;
  if (unjudged === undefined) {
    const check = policySensitivity(candidate, baseline, qrels, options);
    scored.push(check.irrelevant, check.condensed);
    verdict = check.verdict;
    explanation = check.explanation;
  } else {
    scored.push(compareRuns(candidate, baseline, qrels, { ...options, unjudged }));
  }
  for (const c of scored) policies[c.unjudged] = summarize(c);

  const regression = scored.some((c) => c.significant && c.meanDifference < 0);
  const failed =
    (failOn !== undefined && regression) || (failOn === 'inconclusive' && verdict === 'inconclusive');
  const first = scored[0] as RunComparison;
  io.stdout(
    JSON.stringify(
      {
        command,
        metric,
        k,
        alpha: first.alpha,
        policies,
        ...(verdict === undefined ? {} : { verdict, explanation }),
        regression,
        ...(failOn === undefined ? {} : { failOn, failed }),
      },
      null,
      2,
    ) + '\n',
  );
  return failed ? 1 : 0;
}

/**
 * Runs the command line against the given arguments, without the leading `node` and script
 * path. A refusal from the library is printed to stderr with its stable code and returns 2,
 * which keeps "the candidate regressed" (1) apart from "the files could not be scored" (2) in
 * a CI log.
 */
export function runCli(argv: readonly string[], io: Partial<CliIo> = {}): CliExitCode {
  const full: CliIo = {
    readFile: io.readFile ?? ((path) => readFileSync(path, 'utf8')),
    stdout: io.stdout ?? ((text) => void process.stdout.write(text)),
    stderr: io.stderr ?? ((text) => void process.stderr.write(text)),
  };
  try {
    return execute(argv, full);
  } catch (error) {
    if (error instanceof RetrievalEvalError) {
      full.stderr(`${error.code}: ${error.message}\n`);
    } else if (error instanceof UsageError) {
      full.stderr(`${error.message}\nRun retrieval-eval-stats --help for the options.\n`);
    } else {
      full.stderr(`${error instanceof Error ? error.message : String(error)}\n`);
    }
    return 2;
  }
}
