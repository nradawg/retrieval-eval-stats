import { fail, show } from './errors.js';
import type { Qrels, TopicJudgments } from './qrels.js';
import type { Run, TopicRun } from './run.js';

/**
 * What to do with a retrieved document that nobody judged.
 *
 * 'irrelevant' scores it as gain 0, which is what trec_eval does. It is unbiased only when the
 * judgment pool covered the system being scored. When the pool was built from an older system,
 * every genuinely novel document the new system finds is charged as a miss.
 *
 * 'condensed' removes unjudged documents from the ranking and evaluates what is left, which is
 * Sakai's condensed list. It removes the pool bias against novel results and introduces a
 * different one: a system that returns mostly unjudged documents has its few judged relevant
 * ones promoted to the top of a much shorter list.
 *
 * The two policies can order the same pair of systems differently on the same data, so this
 * module has no default. See policySensitivity in ./significance.ts for the check that says
 * whether your conclusion survives both.
 */
export type UnjudgedPolicy = 'irrelevant' | 'condensed';

/** 'linear' uses the grade itself, as trec_eval does. 'exponential' uses 2^grade - 1. */
export type GainFunction = 'linear' | 'exponential';

/** What to do with a topic that has judgments but no rows in the run. */
export type MissingTopicPolicy = 'error' | 'zero' | 'skip';

/**
 * A metric value together with the range it could take over the tiebreaks the system left
 * unspecified. When min and max differ, any single reported number is a choice the evaluator
 * made and not something the system earned.
 */
export interface Band {
  readonly expected: number;
  readonly min: number;
  readonly max: number;
}

export interface EvaluateOptions {
  readonly k: number;
  readonly unjudged: UnjudgedPolicy;
  readonly gain?: GainFunction;
  readonly missingTopics?: MissingTopicPolicy;
  /** Throw when any per topic band is wider than this. Use 0 to require exact determinism. */
  readonly requireTieStability?: number;
}

export interface TopicEvaluation {
  readonly topic: string;
  /** Documents the run returned for this topic, before any policy was applied. */
  readonly retrieved: number;
  /** Documents occupying the scored top k after the unjudged policy was applied. */
  readonly retrievedInTopK: number;
  /** Unjudged documents in the raw top k. High values mean the number below is fragile. */
  readonly unjudgedInTopK: number;
  /** Judged fraction of the raw top k, or null when the run returned nothing for the topic. */
  readonly judgedAtK: number | null;
  readonly tieGroupsInTopK: number;
  readonly largestTieGroupInTopK: number;
  readonly ndcg: Band | null;
  readonly recall: Band | null;
  readonly reciprocalRank: Band;
  readonly precision: Band;
  readonly bpref: number | null;
  readonly notes: readonly string[];
}

export interface MeanMetrics {
  readonly ndcg: Band;
  readonly recall: Band;
  readonly reciprocalRank: Band;
  readonly precision: Band;
  readonly bpref: number;
  readonly judgedAtK: number;
}

export interface Denominators {
  readonly ndcg: number;
  readonly recall: number;
  readonly reciprocalRank: number;
  readonly precision: number;
  readonly bpref: number;
  readonly judgedAtK: number;
}

export interface RunEvaluation {
  readonly k: number;
  readonly unjudged: UnjudgedPolicy;
  readonly gain: GainFunction;
  readonly relevantAtLeast: number;
  readonly perTopic: readonly TopicEvaluation[];
  readonly mean: MeanMetrics;
  /**
   * How many topics each mean was actually averaged over. Metrics drop topics for different
   * reasons, so these are not all the same number, and a mean is not comparable across runs
   * unless the denominator matches.
   */
  readonly denominators: Denominators;
  readonly topicsEvaluated: readonly string[];
  readonly topicsMissingFromRun: readonly string[];
  readonly tieAmbiguousTopics: readonly string[];
}

function discount(rank: number): number {
  return 1 / Math.log2(rank + 1);
}

function gainValue(grade: number, fn: GainFunction): number {
  return fn === 'exponential' ? Math.pow(2, grade) - 1 : grade;
}

function band(expected: number, min: number, max: number): Band {
  return { expected, min, max };
}

/** A tie group after the unjudged policy has been applied, carrying only what the metrics need. */
interface ScoredGroup {
  readonly startRank: number;
  readonly size: number;
  readonly gains: readonly number[];
  readonly relevant: number;
}

function usableSlots(group: ScoredGroup, k: number): number {
  return Math.max(0, Math.min(group.size, k - group.startRank + 1));
}

function sumDiscount(startRank: number, count: number): number {
  let total = 0;
  for (let i = 0; i < count; i++) total += discount(startRank + i);
  return total;
}

/**
 * Rebuilds the ranking under a policy. Under 'condensed' the unjudged documents are removed
 * before ranks are assigned, which is the whole mechanism of the policy: the surviving
 * documents move up.
 */
function projectRanking(
  run: TopicRun,
  judged: TopicJudgments,
  policy: UnjudgedPolicy,
  threshold: number,
): ScoredGroup[] {
  const groups: ScoredGroup[] = [];
  let nextRank = 1;
  for (const group of run.groups) {
    const gains: number[] = [];
    let relevant = 0;
    for (const docId of group.docIds) {
      const grade = judged.gains.get(docId);
      if (grade === undefined) {
        if (policy === 'condensed') continue;
        gains.push(0);
        continue;
      }
      gains.push(grade);
      if (grade >= threshold) relevant++;
    }
    if (gains.length === 0) continue;
    groups.push({ startRank: nextRank, size: gains.length, gains, relevant });
    nextRank += gains.length;
  }
  return groups;
}

function dcgBand(groups: readonly ScoredGroup[], k: number, fn: GainFunction): Band {
  let expected = 0;
  let min = 0;
  let max = 0;
  for (const group of groups) {
    const slots = usableSlots(group, k);
    if (slots === 0) continue;
    const discounts = sumDiscount(group.startRank, slots);
    const values = group.gains.map((g) => gainValue(g, fn));

    // Expectation over a uniformly random order inside the group. Every slot is equally likely
    // to hold any member, so each slot contributes the group mean. This is exact, not sampled.
    let sum = 0;
    for (const v of values) sum += v;
    expected += (sum / group.size) * discounts;

    // Bounds come from the rearrangement inequality. Discounts decrease with rank, so the best
    // case pairs the largest gains with the earliest slots and the worst case pairs the
    // smallest gains with them. When the cutoff slices the group, only `slots` members land
    // inside k, so the adversary gets to choose which ones.
    const descending = [...values].sort((a, b) => b - a);
    const ascending = [...values].sort((a, b) => a - b);
    for (let i = 0; i < slots; i++) {
      const d = discount(group.startRank + i);
      max += (descending[i] as number) * d;
      min += (ascending[i] as number) * d;
    }
  }
  return band(expected, min, max);
}

/**
 * The ideal DCG. It is computed from every judgment for the topic and never from the documents
 * the run happened to return, which is the single most common way to make this number wrong.
 */
function idealDcg(judged: TopicJudgments, k: number, fn: GainFunction): number {
  let total = 0;
  const limit = Math.min(k, judged.idealGains.length);
  for (let i = 0; i < limit; i++) {
    total += gainValue(judged.idealGains[i] as number, fn) * discount(i + 1);
  }
  return total;
}

function relevantInTopKBand(groups: readonly ScoredGroup[], k: number): Band {
  let expected = 0;
  let min = 0;
  let max = 0;
  for (const group of groups) {
    const slots = usableSlots(group, k);
    if (slots === 0) continue;
    if (slots >= group.size) {
      expected += group.relevant;
      min += group.relevant;
      max += group.relevant;
      continue;
    }
    // The cutoff cuts through the group. How many relevant documents land inside depends on an
    // order the system never specified, so report the whole hypergeometric range.
    expected += (group.relevant * slots) / group.size;
    max += Math.min(group.relevant, slots);
    min += Math.max(0, slots - (group.size - group.relevant));
  }
  return band(expected, min, max);
}

/**
 * Probability that, in a uniformly random order of a group of `size` documents containing
 * `relevant` relevant ones, the first relevant document sits at one based offset `offset`.
 */
function firstRelevantOffsetProbability(size: number, relevant: number, offset: number): number {
  let p = 1;
  for (let t = 0; t < offset - 1; t++) {
    p *= (size - relevant - t) / (size - t);
  }
  return p * (relevant / (size - offset + 1));
}

function reciprocalRankBand(groups: readonly ScoredGroup[], k: number): Band {
  for (const group of groups) {
    if (group.relevant === 0) continue;
    // Groups before this one hold no relevant document, and group boundaries are fixed, so the
    // first relevant document is always somewhere inside this group.
    const slots = usableSlots(group, k);
    if (slots === 0) return band(0, 0, 0);

    // Best case puts a relevant document in the group's first slot. Worst case puts every non
    // relevant member ahead of the relevant ones, and if that pushes the first relevant past
    // the cutoff the reciprocal rank is 0, because later groups start beyond k by definition.
    const max = 1 / group.startRank;
    const worstOffset = group.size - group.relevant + 1;
    const min = worstOffset <= slots ? 1 / (group.startRank + worstOffset - 1) : 0;

    let expected = 0;
    for (let offset = 1; offset <= slots; offset++) {
      const p = firstRelevantOffsetProbability(group.size, group.relevant, offset);
      expected += p / (group.startRank + offset - 1);
    }
    return band(expected, min, max);
  }
  return band(0, 0, 0);
}

/**
 * bpref, in the Buckley and Voorhees form. It looks only at judged documents, so it is the one
 * metric here whose value does not move when the unjudged policy changes. That is exactly why
 * it belongs in a report next to nDCG: if bpref and nDCG disagree about which system is ahead,
 * the disagreement is about the pool and not about the systems.
 */
function bprefValue(
  run: TopicRun,
  judged: TopicJudgments,
  threshold: number,
): number | null {
  const relevantTotal = judged.relevantCount;
  const denominator = Math.min(relevantTotal, judged.nonRelevantCount);
  if (relevantTotal === 0 || denominator === 0) return null;

  let priorNonRelevant = 0;
  let sum = 0;
  for (const group of run.groups) {
    let nonRelevantHere = 0;
    let relevantHere = 0;
    for (const docId of group.docIds) {
      const grade = judged.gains.get(docId);
      if (grade === undefined) continue;
      if (grade >= threshold) relevantHere++;
      else nonRelevantHere++;
    }
    if (relevantHere > 0) {
      // A relevant document in a tie group has each non relevant group member above it with
      // probability one half, so the expected count is used. The bpref term is capped, so this
      // is the expected count fed through the term rather than the expectation of the term.
      const above = priorNonRelevant + nonRelevantHere / 2;
      const term = 1 - Math.min(above, denominator) / denominator;
      sum += relevantHere * term;
    }
    priorNonRelevant += nonRelevantHere;
  }
  return sum / relevantTotal;
}

/** Expected judged fraction of the raw top k, computed before any policy is applied. */
function judgedFractionAtK(run: TopicRun, judged: TopicJudgments, k: number): number | null {
  if (run.length === 0) return null;
  const denominator = Math.min(k, run.length);
  let expected = 0;
  let rank = 1;
  for (const group of run.groups) {
    const size = group.docIds.length;
    const slots = Math.max(0, Math.min(size, k - rank + 1));
    if (slots > 0) {
      let judgedHere = 0;
      for (const docId of group.docIds) {
        if (judged.gains.has(docId)) judgedHere++;
      }
      expected += (judgedHere * slots) / size;
    }
    rank += size;
  }
  return expected / denominator;
}

function unjudgedCountInTopK(run: TopicRun, judged: TopicJudgments, k: number): number {
  let count = 0;
  let rank = 1;
  for (const group of run.groups) {
    for (const docId of group.docIds) {
      if (rank > k) return count;
      if (!judged.gains.has(docId)) count++;
      rank++;
    }
  }
  return count;
}

const EMPTY_RUN: TopicRun = { topic: '', groups: [], length: 0, largestTieGroup: 0 };

function evaluateTopic(
  topic: string,
  run: TopicRun | undefined,
  judged: TopicJudgments,
  k: number,
  policy: UnjudgedPolicy,
  fn: GainFunction,
  threshold: number,
): TopicEvaluation {
  const actual = run ?? { ...EMPTY_RUN, topic };
  const notes: string[] = [];
  const groups = projectRanking(actual, judged, policy, threshold);

  const idcg = idealDcg(judged, k, fn);
  const dcg = dcgBand(groups, k, fn);
  let ndcg: Band | null = null;
  if (idcg > 0) {
    // Clamping only absorbs floating point noise. The ideal covers every judged document, so a
    // real ranking cannot exceed it, and a value above 1 by more than rounding would be a bug.
    const clamp = (v: number) => Math.min(1, Math.max(0, v / idcg));
    ndcg = band(clamp(dcg.expected), clamp(dcg.min), clamp(dcg.max));
  } else {
    notes.push(
      `Topic ${show(topic)} has no judged document with a gain above 0, so the ideal DCG is 0 and nDCG is ` +
        `undefined rather than 0. The topic is excluded from the nDCG mean.`,
    );
  }

  const relevantBand = relevantInTopKBand(groups, k);
  let recall: Band | null = null;
  if (judged.relevantCount > 0) {
    const r = judged.relevantCount;
    recall = band(relevantBand.expected / r, relevantBand.min / r, relevantBand.max / r);
  } else {
    notes.push(
      `Topic ${show(topic)} has no relevant judged document at the threshold ${threshold}, so recall has a ` +
        `zero denominator and is undefined. The topic is excluded from the recall mean.`,
    );
  }

  // Precision always divides by k, not by the number of documents returned. Dividing by the
  // shorter length would reward a system for returning less, and under the condensed policy it
  // would reward a system for having more of its list unjudged.
  const precision = band(relevantBand.expected / k, relevantBand.min / k, relevantBand.max / k);
  const reciprocalRank = reciprocalRankBand(groups, k);
  const bpref = bprefValue(actual, judged, threshold);
  if (bpref === null && judged.relevantCount > 0) {
    notes.push(
      `Topic ${show(topic)} has no judged non relevant document, so the bpref denominator is 0 and bpref is ` +
        `undefined. The topic is excluded from the bpref mean.`,
    );
  }

  let retrievedInTopK = 0;
  let tieGroupsInTopK = 0;
  let largestTieGroupInTopK = 0;
  for (const group of groups) {
    const slots = usableSlots(group, k);
    if (slots === 0) continue;
    retrievedInTopK += slots;
    tieGroupsInTopK++;
    if (group.size > largestTieGroupInTopK) largestTieGroupInTopK = group.size;
  }

  if (actual.length === 0) {
    notes.push(
      `The run returned no document for topic ${show(topic)}, so every metric for it is 0 by construction ` +
        `rather than by measurement.`,
    );
  }

  const unjudgedInTopK = unjudgedCountInTopK(actual, judged, k);
  if (policy === 'condensed' && unjudgedInTopK > 0) {
    notes.push(
      `The condensed policy removed ${unjudgedInTopK} unjudged document(s) from the top ${k} of topic ` +
        `${show(topic)} and promoted everything below them, so this score was measured on a shorter list ` +
        `than the system actually returned.`,
    );
  }

  return {
    topic,
    retrieved: actual.length,
    retrievedInTopK,
    unjudgedInTopK,
    judgedAtK: judgedFractionAtK(actual, judged, k),
    tieGroupsInTopK,
    largestTieGroupInTopK,
    ndcg,
    recall,
    reciprocalRank,
    precision,
    bpref,
    notes,
  };
}

function meanBand(values: readonly Band[]): Band {
  let e = 0;
  let mn = 0;
  let mx = 0;
  for (const v of values) {
    e += v.expected;
    mn += v.min;
    mx += v.max;
  }
  const n = values.length;
  // The mean of the per topic minima is itself achievable, because the tiebreak on one topic
  // does not constrain the tiebreak on another. So this really is the worst case for the mean,
  // not a loose bound on it.
  return band(e / n, mn / n, mx / n);
}

const BAND_METRICS = ['ndcg', 'recall', 'reciprocalRank', 'precision'] as const;

export function evaluateRun(run: Run, qrels: Qrels, options: EvaluateOptions): RunEvaluation {
  const { k } = options;
  if (!Number.isInteger(k) || k < 1) {
    fail(
      'INVALID_OPTION',
      `The cutoff k was ${String(k)}, which is not an integer of at least 1. A cutoff is a count of rank ` +
        `positions, so a fractional or zero cutoff has no meaning and would make precision divide by ` +
        `something that is not a number of slots. Pass the depth you intend to report, for example 10.`,
    );
  }
  if (options.unjudged !== 'irrelevant' && options.unjudged !== 'condensed') {
    fail(
      'INVALID_OPTION',
      `The unjudged policy was ${show(String(options.unjudged))}, which is not one of 'irrelevant' or ` +
        `'condensed'. There is no default because the two policies can rank the same pair of systems in ` +
        `opposite orders on the same data, so leaving it unset would let the library decide your result. ` +
        `Choose one, report which one you chose, and use policySensitivity to check that the conclusion ` +
        `holds under the other.`,
    );
  }
  const fn: GainFunction = options.gain ?? 'linear';
  if (fn !== 'linear' && fn !== 'exponential') {
    fail(
      'INVALID_OPTION',
      `The gain function was ${show(String(options.gain))}, which is not one of 'linear' or 'exponential'. ` +
        `The two produce different nDCG values for the same run and are not comparable with each other, so ` +
        `pick the one your baseline numbers were computed with.`,
    );
  }
  const missing: MissingTopicPolicy = options.missingTopics ?? 'error';
  if (missing !== 'error' && missing !== 'zero' && missing !== 'skip') {
    fail(
      'INVALID_OPTION',
      `The missingTopics policy was ${show(String(options.missingTopics))}, which is not one of 'error', ` +
        `'zero' or 'skip'. Pick the behaviour you want for topics the run never answered.`,
    );
  }

  if (qrels.topics.length === 0) {
    fail(
      'EMPTY_TOPIC_SET',
      `The judgment set contains no topics, so there is nothing to evaluate. Load the qrels before scoring.`,
    );
  }

  // A topic the run answered but nobody judged cannot be scored, and quietly ignoring it means
  // the run was measured on a different topic set than the one being reported.
  for (const topic of run.topics) {
    if (qrels.topic(topic) === undefined) {
      fail(
        'UNKNOWN_TOPIC',
        `The run contains results for topic ${show(topic)}, but the judgment set has no entry for it. Scoring ` +
          `it is impossible and skipping it silently would mean the reported mean covers a different topic ` +
          `set than the run does. Filter the run down to the judged topics yourself, so the count of dropped ` +
          `topics is visible in your own code.`,
      );
    }
  }

  const missingTopics: string[] = [];
  const perTopic: TopicEvaluation[] = [];
  const evaluated: string[] = [];

  for (const topic of qrels.topics) {
    const judged = qrels.topic(topic) as TopicJudgments;
    const topicRun = run.topic(topic);
    if (topicRun === undefined) {
      missingTopics.push(topic);
      if (missing === 'error') {
        fail(
          'MISSING_TOPIC',
          `Topic ${show(topic)} is judged but the run returned nothing for it. Treating it as a zero and ` +
            `dropping it from the mean give different answers, and the gap grows with the number of missing ` +
            `topics, so this module will not choose for you. Set missingTopics to 'zero' to charge the run ` +
            `for the empty result, or to 'skip' to average only over the topics the run answered, and say ` +
            `which one you used when you report the number.`,
        );
      }
      if (missing === 'skip') continue;
    }
    perTopic.push(
      evaluateTopic(topic, topicRun, judged, k, options.unjudged, fn, qrels.relevantAtLeast),
    );
    evaluated.push(topic);
  }

  if (perTopic.length === 0) {
    fail(
      'EMPTY_TOPIC_SET',
      `After applying missingTopics='skip', no topic was left to evaluate, because the run answered none of ` +
        `the ${qrels.topics.length} judged topics. A mean over zero topics is not a score of 0, it is not a ` +
        `score at all. Check that the run and the judgments use the same topic identifiers.`,
    );
  }

  const ndcgs: Band[] = [];
  const recalls: Band[] = [];
  const rrs: Band[] = [];
  const precisions: Band[] = [];
  const bprefs: number[] = [];
  const judgedFractions: number[] = [];
  const ambiguous: string[] = [];

  for (const t of perTopic) {
    if (t.ndcg !== null) ndcgs.push(t.ndcg);
    if (t.recall !== null) recalls.push(t.recall);
    rrs.push(t.reciprocalRank);
    precisions.push(t.precision);
    if (t.bpref !== null) bprefs.push(t.bpref);
    if (t.judgedAtK !== null) judgedFractions.push(t.judgedAtK);

    let widest = 0;
    for (const name of BAND_METRICS) {
      const value = t[name];
      if (value === null) continue;
      const spread = value.max - value.min;
      if (spread > widest) widest = spread;
    }
    if (widest > 1e-12) ambiguous.push(t.topic);
    if (options.requireTieStability !== undefined && widest > options.requireTieStability) {
      fail(
        'TIE_AMBIGUOUS',
        `Topic ${show(t.topic)} has a metric that ranges over ${widest.toFixed(6)} depending on how ties in ` +
          `the run are broken, which is wider than the requireTieStability limit of ` +
          `${options.requireTieStability}. Its largest tie group inside the cutoff holds ` +
          `${t.largestTieGroupInTopK} documents. Either break the ties in the retrieval system, where there ` +
          `is a reason to prefer one document, or report the band rather than a single number.`,
      );
    }
  }

  if (ndcgs.length === 0) {
    fail(
      'UNDEFINED_MEAN',
      `None of the ${perTopic.length} evaluated topics has a judged document with a gain above 0, so mean ` +
        `nDCG has no defined value. Reporting 0 here would look like a measured failure rather than a missing ` +
        `denominator. Check the grade column of the judgments.`,
    );
  }

  const meanNumber = (values: readonly number[]): number => {
    if (values.length === 0) return 0;
    let sum = 0;
    for (const v of values) sum += v;
    return sum / values.length;
  };

  return {
    k,
    unjudged: options.unjudged,
    gain: fn,
    relevantAtLeast: qrels.relevantAtLeast,
    perTopic,
    mean: {
      ndcg: meanBand(ndcgs),
      recall: recalls.length > 0 ? meanBand(recalls) : band(0, 0, 0),
      reciprocalRank: meanBand(rrs),
      precision: meanBand(precisions),
      bpref: meanNumber(bprefs),
      judgedAtK: meanNumber(judgedFractions),
    },
    denominators: {
      ndcg: ndcgs.length,
      recall: recalls.length,
      reciprocalRank: rrs.length,
      precision: precisions.length,
      bpref: bprefs.length,
      judgedAtK: judgedFractions.length,
    },
    topicsEvaluated: evaluated,
    topicsMissingFromRun: missingTopics,
    tieAmbiguousTopics: ambiguous,
  };
}
