/**
 * Every refusal in this module carries a stable code so callers can branch on the
 * reason without matching on prose. The prose itself is written for a human who is
 * about to publish a number and needs to know why the number was withheld.
 */
export type RetrievalEvalErrorCode =
  | 'EMPTY_JUDGMENTS'
  | 'INVALID_FIELD'
  | 'DUPLICATE_JUDGMENT'
  | 'NEGATIVE_GAIN'
  | 'AMBIGUOUS_THRESHOLD'
  | 'NO_RELEVANT_JUDGMENTS'
  | 'DUPLICATE_RUN_ENTRY'
  | 'INVALID_SCORE'
  | 'PARSE_ERROR'
  | 'RANK_SCORE_CONFLICT'
  | 'UNKNOWN_TOPIC'
  | 'MISSING_TOPIC'
  | 'INVALID_OPTION'
  | 'TIE_AMBIGUOUS'
  | 'EMPTY_TOPIC_SET'
  | 'TOPIC_SET_MISMATCH'
  | 'NON_FINITE_MEASUREMENT'
  | 'UNDEFINED_MEAN';

export class RetrievalEvalError extends Error {
  readonly code: RetrievalEvalErrorCode;

  constructor(code: RetrievalEvalErrorCode, message: string) {
    super(message);
    this.name = 'RetrievalEvalError';
    this.code = code;
  }
}

export function fail(code: RetrievalEvalErrorCode, message: string): never {
  throw new RetrievalEvalError(code, message);
}

/** Quotes an identifier so that a stray space or an empty string is visible in the message. */
export function show(value: string): string {
  return JSON.stringify(value);
}
