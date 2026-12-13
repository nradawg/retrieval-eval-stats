import { fail, show } from './errors.js';
import type { Qrels } from './qrels.js';
import type { Run } from './run.js';
import {
  evaluateRun,
  type Band,
  type EvaluateOptions,
  type RunEvaluation,
  type TopicEvaluation,
  type UnjudgedPolicy,
} from './metrics.js';

export interface PairedObservation {
  readonly topic: string;
  readonly a: number;
  readonly b: number;
}

export interface PairedTestOptions {
  readonly iterations?: number;
  readonly seed?: number;
  /**
   * Below this many topics the randomization test enumerates every sign assignment instead of
   * sampling, which removes the sampling error entirely. Above roughly 20 the enumeration is
   * slower than it is worth.
   */
  readonly exactBelow?: number;
}

export interface PairedTestResult {
  readonly n: number;
  readonly meanDifference: number;
  readonly pValue: number;
  readonly method: 'exact-randomization' | 'sampled-randomization';
  readonly iterations: number;
  /** Null for the exact method, which does not draw random numbers and needs no seed. */
  readonly seed: number | null;
  readonly zeroDifferenceTopics: number;
}

export interface BootstrapResult {
  readonly n: number;
  readonly meanDifference: number;
  readonly pValue: number;
  readonly lower: number;
  readonly upper: number;
  readonly confidence: number;
  readonly iterations: number;
  readonly seed: number;
}

/**
 * A small deterministic generator, so a reported p value can be reproduced exactly. Math.random
 * would make the same command print a different number on the second run, which is a poor
 * property for a figure that goes in a table.
 */
function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function differences(pairs: readonly PairedObservation[], caller: string): number[] {
  if (pairs.length === 0) {
    fail(
      'EMPTY_TOPIC_SET',
      `${caller} was given no paired observations. A significance test over zero topics has no null ` +
        `distribution and would return a p value that means nothing. Evaluate both runs first and pair the ` +
        `per topic scores by topic identifier.`,
    );
  }
  const seen = new Set<string>();
  const out: number[] = [];
  for (let i = 0; i < pairs.length; i++) {
    const pair = pairs[i];
    if (pair === undefined) {
      fail('INVALID_FIELD', `${caller} received a sparse array of observations, with a hole at index ${i}.`);
    }
    if (!Number.isFinite(pair.a) || !Number.isFinite(pair.b)) {
      fail(
        'NON_FINITE_MEASUREMENT',
        `${caller} received a non finite score for topic ${show(pair.topic)}, with a=${String(pair.a)} and ` +
          `b=${String(pair.b)}. A NaN propagates through the mean and turns the p value into NaN, which some ` +
          `comparisons then read as "not significant". Remove or repair the topic before testing.`,
      );
    }
    if (seen.has(pair.topic)) {
      fail(
        'TOPIC_SET_MISMATCH',
        `${caller} received topic ${show(pair.topic)} twice. A duplicated topic is counted as two independent ` +
          `observations by the test, which narrows the null distribution and makes the p value smaller than ` +
          `the data supports. Deduplicate the pairs first.`,
      );
    }
    seen.add(pair.topic);
    out.push(pair.a - pair.b);
  }
  return out;
}

function mean(values: readonly number[]): number {
  let sum = 0;
  for (const v of values) sum += v;
  return sum / values.length;
}

/**
 * Fisher's paired randomization test. Under the null the two systems are interchangeable on each
 * topic, so every per topic difference could equally well have carried the opposite sign, and
 * the null distribution is the set of mean differences over all sign assignments.
 */
export function pairedRandomizationTest(
  pairs: readonly PairedObservation[],
  options: PairedTestOptions = {},
): PairedTestResult {
  const diffs = differences(pairs, 'pairedRandomizationTest');
  const n = diffs.length;
  const observed = mean(diffs);
  const target = Math.abs(observed);
  // Sign flipping produces mean differences that are sums of the same floating point terms in a
  // different order, so an exact comparison would miss ties by one unit in the last place and
  // report a p value that is too small.
  const epsilon = 1e-12;

  let zeroes = 0;
  for (const d of diffs) if (d === 0) zeroes++;

  const exactBelow = options.exactBelow ?? 20;
  if (n <= exactBelow) {
    const total = 2 ** n;
    let atLeastAsExtreme = 0;
    for (let mask = 0; mask < total; mask++) {
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const d = diffs[i] as number;
        sum += (mask >> i) & 1 ? -d : d;
      }
      if (Math.abs(sum / n) >= target - epsilon) atLeastAsExtreme++;
    }
    return {
      n,
      meanDifference: observed,
      // No add one correction here. The enumeration is the whole null distribution and it
      // already contains the observed assignment, so the ratio is the exact p value.
      pValue: atLeastAsExtreme / total,
      method: 'exact-randomization',
      iterations: total,
      seed: null,
      zeroDifferenceTopics: zeroes,
    };
  }

  const iterations = options.iterations ?? 10000;
  if (!Number.isInteger(iterations) || iterations < 1) {
    fail(
      'INVALID_OPTION',
      `iterations was ${String(iterations)}, which is not a positive integer. The sampled test cannot report ` +
        `a p value finer than one over the number of samples, so pass at least a few thousand.`,
    );
  }
  const seed = options.seed ?? 20240101;
  const random = mulberry32(seed);
  let atLeastAsExtreme = 0;
  for (let iter = 0; iter < iterations; iter++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const d = diffs[i] as number;
      sum += random() < 0.5 ? -d : d;
    }
    if (Math.abs(sum / n) >= target - epsilon) atLeastAsExtreme++;
  }
  return {
    n,
    meanDifference: observed,
    // The add one correction of Phipson and Smyth. Without it a sample that happens to draw no
    // extreme assignment reports p = 0, which claims more certainty than any finite number of
    // samples can support.
    pValue: (atLeastAsExtreme + 1) / (iterations + 1),
    method: 'sampled-randomization',
    iterations,
    seed,
    zeroDifferenceTopics: zeroes,
  };
}

export interface BootstrapOptions extends PairedTestOptions {
  readonly confidence?: number;
}

/**
 * Paired bootstrap over topics. Resampling topics rather than documents is the point: the topic
 * is the unit that was sampled from a population, and treating documents as the unit would
 * assume that judgments within a topic are independent, which they are not.
 */
export function pairedBootstrap(
  pairs: readonly PairedObservation[],
  options: BootstrapOptions = {},
): BootstrapResult {
  const diffs = differences(pairs, 'pairedBootstrap');
  const n = diffs.length;
  const observed = mean(diffs);
  const iterations = options.iterations ?? 10000;
  const confidence = options.confidence ?? 0.95;
  if (!(confidence > 0 && confidence < 1)) {
    fail(
      'INVALID_OPTION',
      `confidence was ${String(confidence)}, which is not strictly between 0 and 1. Pass a proportion such ` +
        `as 0.95 rather than a percentage such as 95.`,
    );
  }
  const seed = options.seed ?? 20240101;
  const random = mulberry32(seed);

  const means: number[] = [];
  let atLeastAsExtreme = 0;
  const target = Math.abs(observed);
  for (let iter = 0; iter < iterations; iter++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const index = Math.floor(random() * n);
      sum += diffs[index] as number;
    }
    const m = sum / n;
    means.push(m);
    // The p value is computed on the centred resamples, because the bootstrap distribution is
    // centred on the observed difference and not on the null of no difference.
    if (Math.abs(m - observed) >= target - 1e-12) atLeastAsExtreme++;
  }
  means.sort((a, b) => a - b);
  const tail = (1 - confidence) / 2;
  const lowerIndex = Math.max(0, Math.min(means.length - 1, Math.floor(tail * means.length)));
  const upperIndex = Math.max(0, Math.min(means.length - 1, Math.ceil((1 - tail) * means.length) - 1));

  return {
    n,
    meanDifference: observed,
    pValue: (atLeastAsExtreme + 1) / (iterations + 1),
    lower: means[lowerIndex] as number,
    upper: means[upperIndex] as number,
    confidence,
    iterations,
    seed,
  };
}

export type ComparableMetric = 'ndcg' | 'recall' | 'reciprocalRank' | 'precision' | 'bpref';

function bandOf(topic: TopicEvaluation, metric: ComparableMetric): Band | null {
  if (metric === 'bpref') {
    const v = topic.bpref;
    return v === null ? null : { expected: v, min: v, max: v };
  }
  return topic[metric];
}

export interface CompareOptions extends EvaluateOptions {
  readonly metric?: ComparableMetric;
  readonly test?: PairedTestOptions;
  readonly alpha?: number;
}

export interface RunComparison {
  readonly metric: ComparableMetric;
  readonly k: number;
  readonly unjudged: UnjudgedPolicy;
  readonly meanA: number;
  readonly meanB: number;
  readonly meanDifference: number;
  readonly test: PairedTestResult;
  readonly alpha: number;
  readonly significant: boolean;
  /** Mean difference if every tie broke against A and for B, and the reverse. */
  readonly worstCaseDifference: number;
  readonly bestCaseDifference: number;
  /** True when the sign of the difference survives every tiebreak the systems left open. */
  readonly tieRobust: boolean;
  readonly topics: readonly string[];
  readonly evaluationA: RunEvaluation;
  readonly evaluationB: RunEvaluation;
}

export function compareRuns(
  runA: Run,
  runB: Run,
  qrels: Qrels,
  options: CompareOptions,
): RunComparison {
  const metric: ComparableMetric = options.metric ?? 'ndcg';
  const alpha = options.alpha ?? 0.05;
  if (!(alpha > 0 && alpha < 1)) {
    fail(
      'INVALID_OPTION',
      `alpha was ${String(alpha)}, which is not strictly between 0 and 1. Pass a significance level such as ` +
        `0.05 rather than a percentage.`,
    );
  }
  const evaluationA = evaluateRun(runA, qrels, options);
  const evaluationB = evaluateRun(runB, qrels, options);

  const byTopicB = new Map<string, TopicEvaluation>();
  for (const t of evaluationB.perTopic) byTopicB.set(t.topic, t);

  const pairs: PairedObservation[] = [];
  const topics: string[] = [];
  let worst = 0;
  let best = 0;

  for (const a of evaluationA.perTopic) {
    const b = byTopicB.get(a.topic);
    if (b === undefined) {
      fail(
        'TOPIC_SET_MISMATCH',
        `Topic ${show(a.topic)} was evaluated for the first run but not for the second. A paired test needs ` +
          `both systems measured on the same topics, and pairing what is left would silently compare ` +
          `different topic sets. This normally means missingTopics is 'skip' and the two runs answered ` +
          `different topics, so decide whether the unanswered topics count as zeros.`,
      );
    }
    const bandA = bandOf(a, metric);
    const bandB = bandOf(b, metric);
    if (bandA === null || bandB === null) {
      // Undefinedness depends only on the judgments, so this should be symmetric. Guard anyway,
      // because dropping a topic from one side and not the other breaks the pairing.
      if (bandA !== bandB) {
        fail(
          'TOPIC_SET_MISMATCH',
          `Topic ${show(a.topic)} has a defined ${metric} for one run and not the other, which should be ` +
            `impossible because the metric is undefined only when the judgments make it so. Check that both ` +
            `runs were scored against the same judgment set.`,
        );
      }
      continue;
    }
    pairs.push({ topic: a.topic, a: bandA.expected, b: bandB.expected });
    topics.push(a.topic);
    worst += bandA.min - bandB.max;
    best += bandA.max - bandB.min;
  }

  if (pairs.length === 0) {
    fail(
      'EMPTY_TOPIC_SET',
      `No topic has a defined ${metric} for both runs, so there is nothing to compare. This usually means ` +
        `the metric is undefined under these judgments, for example bpref when no document was judged non ` +
        `relevant.`,
    );
  }

  const test = pairedRandomizationTest(pairs, options.test);
  const n = pairs.length;
  const worstMean = worst / n;
  const bestMean = best / n;
  const sign = Math.sign(test.meanDifference);
  const tieRobust = sign !== 0 && Math.sign(worstMean) === sign && Math.sign(bestMean) === sign;

  let meanA = 0;
  let meanB = 0;
  for (const p of pairs) {
    meanA += p.a;
    meanB += p.b;
  }

  return {
    metric,
    k: options.k,
    unjudged: options.unjudged,
    meanA: meanA / n,
    meanB: meanB / n,
    meanDifference: test.meanDifference,
    test,
    alpha,
    significant: test.pValue <= alpha,
    worstCaseDifference: worstMean,
    bestCaseDifference: bestMean,
    tieRobust,
    topics,
    evaluationA,
    evaluationB,
  };
}

export interface PolicySensitivity {
  readonly metric: ComparableMetric;
  readonly k: number;
  readonly irrelevant: RunComparison;
  readonly condensed: RunComparison;
  /** The two policies put the systems in opposite orders. */
  readonly signFlips: boolean;
  /** One policy calls the difference significant and the other does not, or the sign flipped. */
  readonly verdictFlips: boolean;
  readonly verdict: 'agree' | 'inconclusive';
  /** Mean judged fraction of the top k across both runs, the direct measure of pool coverage. */
  readonly meanJudgedAtK: number;
  readonly explanation: string;
}

/**
 * Scores the same pair of runs under both unjudged policies and reports whether the conclusion
 * depends on that choice. When it does, the honest result is that this judgment set cannot
 * separate these systems, and the fix is more judging rather than a different metric.
 */
export function policySensitivity(
  runA: Run,
  runB: Run,
  qrels: Qrels,
  options: Omit<CompareOptions, 'unjudged'>,
): PolicySensitivity {
  const irrelevant = compareRuns(runA, runB, qrels, { ...options, unjudged: 'irrelevant' });
  const condensed = compareRuns(runA, runB, qrels, { ...options, unjudged: 'condensed' });

  const signA = Math.sign(irrelevant.meanDifference);
  const signB = Math.sign(condensed.meanDifference);
  const signFlips = signA !== 0 && signB !== 0 && signA !== signB;
  const verdictFlips = signFlips || irrelevant.significant !== condensed.significant;

  const judged =
    (irrelevant.evaluationA.mean.judgedAtK + irrelevant.evaluationB.mean.judgedAtK) / 2;

  const metric = irrelevant.metric;
  let explanation: string;
  if (signFlips) {
    // The wording follows the sign. Which policy favours the first run depends on which of the
    // two runs was built from the pool, so neither direction can be assumed here.
    const under = (c: RunComparison) =>
      `${c.meanDifference > 0 ? 'leads' : 'trails'} by ${Math.abs(c.meanDifference).toFixed(4)}`;
    explanation =
      `Under the 'irrelevant' policy the first run ${under(irrelevant)} on ` +
      `${metric}, and under the 'condensed' policy it ${under(condensed)}. ` +
      `The two policies order these systems differently on identical data, so the choice of policy, not the ` +
      `retrieval, is producing the conclusion. Only ${(judged * 100).toFixed(1)} percent of the top ` +
      `${options.k} is judged on average, which is the reason the choice matters this much.`;
  } else if (verdictFlips) {
    explanation =
      `Both policies put the same run ahead on ${metric}, but only one of them calls the difference ` +
      `significant at alpha ${irrelevant.alpha}: p is ${irrelevant.test.pValue.toFixed(4)} under ` +
      `'irrelevant' and ${condensed.test.pValue.toFixed(4)} under 'condensed'. The direction is stable and ` +
      `the confidence is not, so report both numbers rather than the more convenient one. Mean judged ` +
      `fraction of the top ${options.k} is ${(judged * 100).toFixed(1)} percent.`;
  } else {
    explanation =
      `Both policies agree on ${metric}: the difference is ${irrelevant.meanDifference.toFixed(4)} under ` +
      `'irrelevant' and ${condensed.meanDifference.toFixed(4)} under 'condensed', and both ` +
      `${irrelevant.significant ? 'reach' : 'fall short of'} significance at alpha ${irrelevant.alpha}. ` +
      `Mean judged fraction of the top ${options.k} is ${(judged * 100).toFixed(1)} percent.`;
  }

  return {
    metric,
    k: options.k,
    irrelevant,
    condensed,
    signFlips,
    verdictFlips,
    verdict: verdictFlips ? 'inconclusive' : 'agree',
    meanJudgedAtK: judged,
    explanation,
  };
}
