/**
 * retrieval-eval-stats
 *
 * Ranking metrics that report what the data supports and refuse what it does not. The ideal
 * ranking behind every nDCG comes from the judgment set rather than from the run, ties in the
 * run are reported as the range they really span, and the handling of unjudged documents is a
 * decision the caller has to make in the open.
 */
export { RetrievalEvalError, type RetrievalEvalErrorCode } from './errors.js';

export {
  buildQrels,
  parseTrecQrels,
  type BuildQrelsOptions,
  type Judgment,
  type Qrels,
  type TopicJudgments,
} from './qrels.js';

export {
  buildRun,
  parseTrecRun,
  type Run,
  type RunEntry,
  type TieGroup,
  type TopicRun,
} from './run.js';

export { parseJsonlQrels, parseJsonlRun } from './jsonl.js';

export {
  evaluateRun,
  type Band,
  type Denominators,
  type EvaluateOptions,
  type GainFunction,
  type MeanMetrics,
  type MissingTopicPolicy,
  type RunEvaluation,
  type TopicEvaluation,
  type UnjudgedPolicy,
} from './metrics.js';

export {
  compareRuns,
  pairedBootstrap,
  pairedRandomizationTest,
  policySensitivity,
  type BootstrapOptions,
  type BootstrapResult,
  type ComparableMetric,
  type CompareOptions,
  type PairedObservation,
  type PairedTestOptions,
  type PairedTestResult,
  type PolicySensitivity,
  type RunComparison,
} from './significance.js';
