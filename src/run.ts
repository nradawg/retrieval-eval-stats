import { fail, show } from './errors.js';

/** One retrieved document and the score the system assigned it. Rank is derived from score. */
export interface RunEntry {
  readonly topic: string;
  readonly docId: string;
  readonly score: number;
}

/**
 * A maximal set of documents the system scored identically. The system expressed no preference
 * inside a group, so the group, not the document, is the unit with a defined rank.
 */
export interface TieGroup {
  readonly score: number;
  readonly docIds: readonly string[];
  /** One based rank of the first slot this group occupies. */
  readonly startRank: number;
}

export interface TopicRun {
  readonly topic: string;
  readonly groups: readonly TieGroup[];
  readonly length: number;
  readonly largestTieGroup: number;
}

export interface Run {
  readonly topics: readonly string[];
  topic(id: string): TopicRun | undefined;
}

function checkIdentifier(value: unknown, field: string, index: number): string {
  if (typeof value !== 'string') {
    fail(
      'INVALID_FIELD',
      `Run entry at index ${index} has a ${field} of type ${typeof value} rather than a string. Identifiers ` +
        `are matched against the judgments by exact string equality, so a numeric identifier here would make ` +
        `every judged document look unjudged. Convert the field to a string before building the run.`,
    );
  }
  if (value.length === 0 || value.trim() !== value) {
    fail(
      'INVALID_FIELD',
      `Run entry at index ${index} has a ${field} of ${show(value)}, which is empty or carries surrounding ` +
        `whitespace. Such an identifier cannot match anything in the judgments, and the document would be ` +
        `counted as unjudged rather than reported as broken. Trim or repair the field at parse time.`,
    );
  }
  return value;
}

export function buildRun(entries: readonly RunEntry[]): Run {
  const byTopic = new Map<string, Map<string, number>>();

  for (let i = 0; i < entries.length; i++) {
    const row = entries[i];
    if (row === undefined) {
      fail(
        'INVALID_FIELD',
        `Run entry at index ${i} is missing. A hole in the array shortens the ranking without any signal, ` +
          `which changes every rank below it. Compact the array before calling buildRun.`,
      );
    }
    const topic = checkIdentifier(row.topic, 'topic', i);
    const docId = checkIdentifier(row.docId, 'docId', i);
    const score = row.score;

    if (typeof score !== 'number' || !Number.isFinite(score)) {
      fail(
        'INVALID_SCORE',
        `Run entry at index ${i} for topic ${show(topic)} and document ${show(docId)} has a score of ` +
          `${String(score)}, which is not a finite number. NaN compares false against everything, so the ` +
          `document would sort into an arbitrary position that depends on the sort implementation rather than ` +
          `on the system. Filter or repair these rows before scoring the run.`,
      );
    }

    let docs = byTopic.get(topic);
    if (docs === undefined) {
      docs = new Map<string, number>();
      byTopic.set(topic, docs);
    }
    const existing = docs.get(docId);
    if (existing !== undefined) {
      fail(
        'DUPLICATE_RUN_ENTRY',
        `Topic ${show(topic)} lists document ${show(docId)} twice, with scores ${existing} and ${score}. A ` +
          `document that occupies two ranks is counted twice by precision and recall and can be credited for a ` +
          `relevant hit it only found once, which is a free score increase for a buggy run. Deduplicate the ` +
          `run before evaluating it.`,
      );
    }
    docs.set(docId, score);
  }

  const topics: string[] = [];
  const table = new Map<string, TopicRun>();

  for (const [topic, docs] of byTopic) {
    // Group by exact score equality. Documents are never ordered inside a group by identifier,
    // which is what trec_eval does when it breaks ties by document id descending. That
    // convention makes the reported metric depend on how documents happen to be named, so two
    // tools scoring the same run disagree and neither is wrong. Here the ambiguity is kept and
    // reported as bounds instead.
    const sorted = [...docs.entries()].sort((a, b) => b[1] - a[1]);
    const groups: TieGroup[] = [];
    let index = 0;
    let largest = 0;
    while (index < sorted.length) {
      const head = sorted[index] as [string, number];
      const score = head[1];
      const docIds: string[] = [];
      while (index < sorted.length) {
        const next = sorted[index] as [string, number];
        if (next[1] !== score) break;
        docIds.push(next[0]);
        index++;
      }
      // Sorted for stable reporting only. Nothing in the metric layer reads this order.
      docIds.sort();
      if (docIds.length > largest) largest = docIds.length;
      groups.push({ score, docIds, startRank: index - docIds.length + 1 });
    }
    topics.push(topic);
    table.set(topic, { topic, groups, length: sorted.length, largestTieGroup: largest });
  }

  topics.sort();

  return { topics, topic: (id: string) => table.get(id) };
}

/**
 * Parses the standard six column TREC run format: topic, iteration, document, rank, score, tag.
 *
 * The rank column is redundant with the score column and the two can disagree, usually because
 * the producer sorted by one field and printed the other. Most tools silently ignore rank and
 * re sort by score, which means a run that looks correct in a text editor is scored in a
 * different order than it reads. This parser refuses the file instead.
 */
export function parseTrecRun(text: string): RunEntry[] {
  const out: RunEntry[] = [];
  const ordering = new Map<string, { rank: number; score: number; docId: string; line: number }[]>();
  const lines = text.split('\n');

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i] ?? '';
    const line = raw.trim();
    if (line.length === 0 || line.startsWith('#')) continue;
    const fields = line.split(/\s+/);
    if (fields.length !== 6) {
      fail(
        'PARSE_ERROR',
        `Line ${i + 1} of the run has ${fields.length} whitespace separated fields rather than 6. The ` +
          `expected layout is topic, iteration, document, rank, score, tag. Reading a differently shaped line ` +
          `positionally would treat some other column as the score and reorder the ranking. The line was: ` +
          `${show(line)}`,
      );
    }
    const topic = fields[0] as string;
    const docId = fields[2] as string;
    const rankText = fields[3] as string;
    const scoreText = fields[4] as string;
    const rank = Number(rankText);
    const score = Number(scoreText);
    if (!Number.isInteger(rank) || rank < 0) {
      fail(
        'PARSE_ERROR',
        `Line ${i + 1} of the run has a rank of ${show(rankText)}, which is not a non negative integer. A ` +
          `malformed rank column normally means the columns are shifted, which would also move the score. ` +
          `Fix the file rather than ignoring the column.`,
      );
    }
    if (!Number.isFinite(score)) {
      fail(
        'PARSE_ERROR',
        `Line ${i + 1} of the run has a score of ${show(scoreText)}, which does not parse as a finite number. ` +
          `The ranking is derived from the score, so a value this parser cannot read would place the document ` +
          `arbitrarily. Fix the file or drop the row deliberately.`,
      );
    }
    out.push({ topic, docId, score });
    let list = ordering.get(topic);
    if (list === undefined) {
      list = [];
      ordering.set(topic, list);
    }
    list.push({ rank, score, docId, line: i + 1 });
  }

  if (out.length === 0) {
    fail(
      'PARSE_ERROR',
      `The run text contained no result lines. Either the file is empty or every line was a comment. Check ` +
        `the path you loaded before continuing.`,
    );
  }

  for (const [topic, list] of ordering) {
    const byRank = [...list].sort((a, b) => a.rank - b.rank);
    for (let i = 1; i < byRank.length; i++) {
      const prev = byRank[i - 1] as { rank: number; score: number; docId: string; line: number };
      const cur = byRank[i] as { rank: number; score: number; docId: string; line: number };
      if (cur.score > prev.score) {
        fail(
          'RANK_SCORE_CONFLICT',
          `Topic ${show(topic)} lists document ${show(cur.docId)} at rank ${cur.rank} with score ${cur.score}, ` +
            `above document ${show(prev.docId)} at the earlier rank ${prev.rank} with the lower score ` +
            `${prev.score}. The rank column and the score column describe different rankings, so the file does ` +
            `not say which order the system intended. Regenerate the run from a single sort, then evaluate it. ` +
            `The conflicting lines are ${prev.line} and ${cur.line}.`,
        );
      }
    }
  }

  return out;
}
