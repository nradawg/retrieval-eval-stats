import { fail, show } from './errors.js';

/** One human judgment: how useful `docId` is for `topic`, on a non negative graded scale. */
export interface Judgment {
  readonly topic: string;
  readonly docId: string;
  readonly gain: number;
}

export interface TopicJudgments {
  readonly topic: string;
  /** Every judged document for this topic and its graded gain. Unjudged documents are absent. */
  readonly gains: ReadonlyMap<string, number>;
  /**
   * All judged gains for the topic sorted descending. This is the ideal ranking, and it
   * is the only legitimate source of an ideal DCG. It deliberately covers documents that
   * no run retrieved, because a system that missed them should be charged for missing them.
   */
  readonly idealGains: readonly number[];
  readonly relevantCount: number;
  readonly nonRelevantCount: number;
  readonly judgedCount: number;
}

export interface Qrels {
  /** A document counts as relevant for recall, MRR and bpref when its gain reaches this value. */
  readonly relevantAtLeast: number;
  readonly topics: readonly string[];
  topic(id: string): TopicJudgments | undefined;
  /** Total judged documents across every topic, useful for reporting pool size. */
  readonly judgedCount: number;
}

export interface BuildQrelsOptions {
  /**
   * Threshold at which a graded gain counts as relevant. Left unset it is 1, which matches
   * the TREC convention, but the constructor refuses to assume it when the gains in the file
   * make that assumption suspicious.
   */
  readonly relevantAtLeast?: number;
}

function checkIdentifier(value: unknown, field: string, index: number): string {
  if (typeof value !== 'string') {
    fail(
      'INVALID_FIELD',
      `Judgment at index ${index} has a ${field} of type ${typeof value} rather than a string. ` +
        `Topic and document identifiers are compared by exact string equality, so a number or a null here ` +
        `would silently fail to match the run. Convert the field to a string before building the judgments.`,
    );
  }
  if (value.length === 0) {
    fail(
      'INVALID_FIELD',
      `Judgment at index ${index} has an empty ${field}. An empty identifier matches nothing in the run, ` +
        `so the judgment would quietly shrink the ideal ranking without ever being reported as missing. ` +
        `Drop the row or repair the identifier.`,
    );
  }
  if (value.trim() !== value) {
    fail(
      'INVALID_FIELD',
      `Judgment at index ${index} has a ${field} of ${show(value)} with leading or trailing whitespace. ` +
        `That is almost always a column splitting bug in the parser, and it produces an identifier that never ` +
        `matches the same document in the run. Trim the field at parse time, deliberately, so you can see how ` +
        `many rows it affected.`,
    );
  }
  return value;
}

export function buildQrels(judgments: readonly Judgment[], options: BuildQrelsOptions = {}): Qrels {
  if (judgments.length === 0) {
    fail(
      'EMPTY_JUDGMENTS',
      `No judgments were supplied. Every metric in this module is defined against a judgment set, and an empty ` +
        `set would make nDCG, recall and MRR undefined for every topic rather than zero. Load the qrels file ` +
        `before calling buildQrels.`,
    );
  }

  const threshold = options.relevantAtLeast;
  if (threshold !== undefined && (!Number.isFinite(threshold) || threshold <= 0)) {
    fail(
      'INVALID_OPTION',
      `relevantAtLeast was ${String(threshold)}, which is not a finite number above zero. The threshold ` +
        `separates relevant from non relevant, so a value of zero or below would mark every judged document ` +
        `relevant, including the ones a human explicitly judged useless. Pass the grade at which your ` +
        `assessors considered a document useful, for example 1 on a 0 to 3 scale.`,
    );
  }

  const byTopic = new Map<string, Map<string, number>>();
  let maxGain = 0;
  let sawFractionalBelowOne = false;

  for (let i = 0; i < judgments.length; i++) {
    const row = judgments[i];
    if (row === undefined) {
      fail(
        'INVALID_FIELD',
        `Judgment at index ${i} is missing. A sparse array of judgments usually means a filter or a map left ` +
          `holes behind, and a hole here silently removes a document from the ideal ranking. Compact the array ` +
          `before calling buildQrels.`,
      );
    }
    const topic = checkIdentifier(row.topic, 'topic', i);
    const docId = checkIdentifier(row.docId, 'docId', i);
    const gain = row.gain;

    if (typeof gain !== 'number' || !Number.isFinite(gain)) {
      fail(
        'INVALID_FIELD',
        `Judgment at index ${i} for topic ${show(topic)} and document ${show(docId)} has a gain of ` +
          `${String(gain)}, which is not a finite number. A NaN gain compares false against every threshold, ` +
          `so the document would be counted as judged and yet never counted as relevant, quietly deflating ` +
          `recall. Parse the grade column as a number and reject the row upstream if it is not one.`,
      );
    }
    if (gain < 0) {
      fail(
        'NEGATIVE_GAIN',
        `Judgment at index ${i} for topic ${show(topic)} and document ${show(docId)} has a gain of ${gain}. ` +
          `A negative grade, and in particular the -1 that appears in some TREC qrels, means the assessor could ` +
          `not use the document rather than that the document is irrelevant. Those two readings produce ` +
          `different denominators, so this module will not choose for you. Either drop the rows or map them to ` +
          `0 yourself and pass the result.`,
      );
    }

    if (gain > maxGain) maxGain = gain;
    if (gain > 0 && gain < 1) sawFractionalBelowOne = true;

    let docs = byTopic.get(topic);
    if (docs === undefined) {
      docs = new Map<string, number>();
      byTopic.set(topic, docs);
    }
    const existing = docs.get(docId);
    if (existing !== undefined) {
      fail(
        'DUPLICATE_JUDGMENT',
        `Topic ${show(topic)} has two judgments for document ${show(docId)}, with gains ${existing} and ` +
          `${gain}. A repeated document inflates the ideal ranking by counting the same document twice, which ` +
          `lowers every nDCG for the topic, and when the two gains disagree there is no defensible way to pick ` +
          `one. Deduplicate the judgment list and resolve the conflict before calling buildQrels.`,
      );
    }
    docs.set(docId, gain);
  }

  if (maxGain === 0) {
    fail(
      'NO_RELEVANT_JUDGMENTS',
      `Every one of the ${judgments.length} judgments has a gain of 0, so no document is relevant anywhere in ` +
        `the judgment set. nDCG and recall have a zero denominator under these judgments and would either ` +
        `divide by zero or, worse, be reported as 0 as though the systems had failed. Check that the grade ` +
        `column was read from the right position in the file.`,
    );
  }

  // The default threshold of 1 is only safe when the grading scale actually uses integers.
  // A scale of 0.0 to 0.9 with the default would mark nothing relevant and report an honest
  // looking recall of 0 for every system, so refuse instead of guessing the scale.
  if (threshold === undefined && maxGain < 1 && sawFractionalBelowOne) {
    fail(
      'AMBIGUOUS_THRESHOLD',
      `The largest gain in the judgment set is ${maxGain}, which is below the default relevance threshold of 1, ` +
        `and some gains fall strictly between 0 and 1. With the default threshold nothing would count as ` +
        `relevant and recall and MRR would be 0 for every system, which reads like a result rather than a ` +
        `configuration mistake. Pass relevantAtLeast explicitly for this grading scale.`,
    );
  }

  const effectiveThreshold = threshold ?? 1;
  const topics: string[] = [];
  const table = new Map<string, TopicJudgments>();
  let judgedTotal = 0;

  for (const [topic, docs] of byTopic) {
    const idealGains = [...docs.values()].sort((a, b) => b - a);
    let relevantCount = 0;
    for (const gain of idealGains) {
      if (gain >= effectiveThreshold) relevantCount++;
    }
    topics.push(topic);
    judgedTotal += idealGains.length;
    table.set(topic, {
      topic,
      gains: docs,
      idealGains,
      relevantCount,
      nonRelevantCount: idealGains.length - relevantCount,
      judgedCount: idealGains.length,
    });
  }

  topics.sort();

  return {
    relevantAtLeast: effectiveThreshold,
    topics,
    topic: (id: string) => table.get(id),
    judgedCount: judgedTotal,
  };
}

/**
 * Parses the standard four column TREC qrels format: topic, iteration, document, grade.
 * The iteration column is ignored by every evaluation tool and is ignored here too, but the
 * column must be present, because a three column file is usually a different format entirely
 * and reading it positionally would put the grade where the document identifier belongs.
 */
export function parseTrecQrels(text: string): Judgment[] {
  const out: Judgment[] = [];
  const lines = text.split('\n');
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i] ?? '';
    const line = raw.trim();
    if (line.length === 0 || line.startsWith('#')) continue;
    const fields = line.split(/\s+/);
    if (fields.length !== 4) {
      fail(
        'PARSE_ERROR',
        `Line ${i + 1} of the qrels has ${fields.length} whitespace separated fields rather than 4. The ` +
          `expected layout is topic, iteration, document, grade. Reading a differently shaped line positionally ` +
          `would assign the grade column to the wrong field and produce judgments that look valid, so the parse ` +
          `stops here. The line was: ${show(line)}`,
      );
    }
    const topic = fields[0] as string;
    const docId = fields[2] as string;
    const gainText = fields[3] as string;
    const gain = Number(gainText);
    if (!Number.isFinite(gain)) {
      fail(
        'PARSE_ERROR',
        `Line ${i + 1} of the qrels has a grade of ${show(gainText)}, which does not parse as a number. A ` +
          `non numeric grade usually means the columns are shifted by one. Fix the file or the column order ` +
          `rather than coercing the value.`,
      );
    }
    out.push({ topic, docId, gain });
  }
  if (out.length === 0) {
    fail(
      'PARSE_ERROR',
      `The qrels text contained no judgment lines. Either the file is empty or every line was a comment. ` +
        `Check the path you loaded before continuing.`,
    );
  }
  return out;
}
