import { fail, show } from './errors.js';
import type { Judgment } from './qrels.js';
import type { RunEntry } from './run.js';

/**
 * Field names accepted for each column, in the order they are tried. They cover the layouts
 * that exist in practice: this module's own types, ir_datasets and ranx style snake case, and
 * the hyphenated BEIR headers. Exactly one alias per column may be present on a row. Two of
 * them on the same row means the producer wrote two different things, and picking the first
 * would hide which one the evaluation actually read.
 */
const TOPIC_FIELDS = ['topic', 'query_id', 'queryId', 'query-id', 'qid'] as const;
const DOC_FIELDS = ['docId', 'doc_id', 'docid', 'corpus-id', 'corpus_id'] as const;
const GAIN_FIELDS = ['gain', 'relevance', 'rel', 'label', 'grade'] as const;
const SCORE_FIELDS = ['score'] as const;

type Row = Record<string, unknown>;

function parseRows(text: string, what: string): { row: Row; line: number }[] {
  const out: { row: Row; line: number }[] = [];
  const lines = text.split('\n');
  for (let i = 0; i < lines.length; i++) {
    const line = (lines[i] ?? '').trim();
    if (line.length === 0) continue;
    let value: unknown;
    try {
      value = JSON.parse(line);
    } catch {
      fail(
        'PARSE_ERROR',
        `Line ${i + 1} of the ${what} is not valid JSON. JSON Lines holds one complete object per line, so a ` +
          `pretty printed file or a single top level array will fail here. Skipping the line would shrink the ` +
          `${what} without any signal, so the parse stops. The line began: ${show(line.slice(0, 80))}`,
      );
    }
    if (typeof value !== 'object' || value === null || Array.isArray(value)) {
      fail(
        'PARSE_ERROR',
        `Line ${i + 1} of the ${what} parsed as JSON but is not an object. Each line has to be one record ` +
          `with named fields, because a bare array would have to be read positionally and the column order ` +
          `is exactly what differs between tools.`,
      );
    }
    out.push({ row: value as Row, line: i + 1 });
  }
  if (out.length === 0) {
    fail(
      'PARSE_ERROR',
      `The ${what} text contained no records. Either the file is empty or the wrong path was loaded. Check ` +
        `it before continuing.`,
    );
  }
  return out;
}

function pick(row: Row, names: readonly string[], column: string, what: string, line: number): unknown {
  const present = names.filter((name) => row[name] !== undefined);
  if (present.length === 0) {
    fail(
      'PARSE_ERROR',
      `Line ${line} of the ${what} has no ${column} field. The accepted names are ${names.join(', ')}. The ` +
        `fields on the line are ${Object.keys(row).join(', ') || 'none'}. Rename the field upstream rather ` +
        `than have this parser guess which of them is the ${column}.`,
    );
  }
  if (present.length > 1) {
    fail(
      'PARSE_ERROR',
      `Line ${line} of the ${what} carries more than one ${column} field: ${present.join(' and ')}. They may ` +
        `not agree, and reading the first one would hide which value was scored. Keep one of them.`,
    );
  }
  return row[present[0] as string];
}

/**
 * Identifiers are strings everywhere else in this module. JSON producers routinely write
 * `"query_id": 12` though, and the same identifier arrives as the text `12` from a TREC file,
 * so an integer is converted to its decimal string here, once, at the file boundary. Anything
 * else that is not a string is refused.
 */
function identifier(value: unknown, column: string, what: string, line: number): string {
  if (typeof value === 'string') return value;
  if (typeof value === 'number' && Number.isSafeInteger(value)) return String(value);
  fail(
    'PARSE_ERROR',
    `Line ${line} of the ${what} has a ${column} of ${JSON.stringify(value)}, which is neither a string nor ` +
      `an integer. Identifiers are matched by exact string equality, and there is no single obvious string ` +
      `for this value. Write the identifier as a string in the file.`,
  );
}

function numeric(value: unknown, column: string, what: string, line: number): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  fail(
    'PARSE_ERROR',
    `Line ${line} of the ${what} has a ${column} of ${JSON.stringify(value)}, which is not a finite JSON ` +
      `number. A quoted number is refused as well, because it usually means the whole column went through ` +
      `a string conversion that may also have altered it. Write the ${column} as a number.`,
  );
}

/**
 * Parses judgments from JSON Lines, one object per line. The topic, document and grade may be
 * named as in this module (`topic`, `docId`, `gain`) or as in the common Python tooling
 * (`query_id`, `doc_id`, `relevance`, and the BEIR `query-id`, `corpus-id`). A qrels row that
 * names its grade `score` is refused on purpose: `score` is what a run calls its column, and a
 * run file passed as the judgments would otherwise be accepted.
 */
export function parseJsonlQrels(text: string): Judgment[] {
  return parseRows(text, 'qrels').map(({ row, line }) => {
    if (row['score'] !== undefined && GAIN_FIELDS.every((name) => row[name] === undefined)) {
      fail(
        'PARSE_ERROR',
        `Line ${line} of the qrels has a score field and no grade field. That is the shape of a run, and ` +
          `reading system scores as human grades would produce judgments that look valid. If this really is ` +
          `a judgment file, rename the column to one of ${GAIN_FIELDS.join(', ')}.`,
      );
    }
    return {
      topic: identifier(pick(row, TOPIC_FIELDS, 'topic', 'qrels', line), 'topic', 'qrels', line),
      docId: identifier(pick(row, DOC_FIELDS, 'document', 'qrels', line), 'document', 'qrels', line),
      gain: numeric(pick(row, GAIN_FIELDS, 'grade', 'qrels', line), 'grade', 'qrels', line),
    };
  });
}

/**
 * Parses a run from JSON Lines, one retrieved document per line with a `score`. A `rank` field
 * is not read. Rank is derived from the score by `buildRun`, which is also where equal scores
 * become tie groups instead of an order nobody chose.
 */
export function parseJsonlRun(text: string): RunEntry[] {
  return parseRows(text, 'run').map(({ row, line }) => ({
    topic: identifier(pick(row, TOPIC_FIELDS, 'topic', 'run', line), 'topic', 'run', line),
    docId: identifier(pick(row, DOC_FIELDS, 'document', 'run', line), 'document', 'run', line),
    score: numeric(pick(row, SCORE_FIELDS, 'score', 'run', line), 'score', 'run', line),
  }));
}
