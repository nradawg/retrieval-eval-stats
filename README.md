# retrieval-eval-stats

nDCG, recall and MRR you can defend. The ideal ranking comes from the judgments and not from the run, ties are reported as the range they actually span, and the handling of unjudged documents is a decision you have to make in the open.

```ts
import {
  buildQrels,
  buildRun,
  evaluateRun,
  policySensitivity,
} from 'retrieval-eval-stats';

const qrels = buildQrels(judgments);          // { topic, docId, gain }
const candidate = buildRun(candidateResults); // { topic, docId, score }
const baseline = buildRun(baselineResults);

const scored = evaluateRun(candidate, qrels, {
  k: 10,
  unjudged: 'irrelevant',   // required, there is no default
  gain: 'linear',
  missingTopics: 'zero',
});

scored.mean.ndcg;          // { expected, min, max } over the tiebreaks the run left open
scored.denominators.ndcg;  // how many topics that mean was actually averaged over
scored.mean.judgedAtK;     // fraction of the top 10 anyone ever looked at

const check = policySensitivity(candidate, baseline, qrels, { k: 10, metric: 'ndcg' });
if (check.verdict === 'inconclusive') {
  console.warn(check.explanation);
}
```

## The ideal ranking cannot come from the run

Normalised DCG divides the run's discounted gain by the discounted gain of a perfect ranking. The perfect ranking is a property of the topic, so it has to be built from every judgment for that topic. Building it from the documents the run returned grades the run against itself.

Take a topic with five judged documents, graded 3, 3, 2, 1 and 0. A system returns exactly one document, the one graded 2.

- Ideal from the run: the run holds one document with gain 2, so the perfect ranking of that set is that same document at rank 1. DCG and ideal DCG are both 2, and nDCG is **1.000**.
- Ideal from the judgments: the perfect ranking is 3, 3, 2, 1, whose DCG at 10 is 6.3235. The run scores 2. nDCG is **0.3163**.

The failure is not a rounding difference, it is a reversal. Under the first form the way to a perfect score is to return almost nothing, and the fewer documents a system returns the better it looks. Padding the same run with three unjudged documents leaves the number at 1.000, because the padding joins the ideal too.

`buildQrels` computes `idealGains` once per topic from every judgment it was given, retrieved or not, and `evaluateRun` truncates that list at `k`. A system is charged for the relevant documents it never found, which is the entire point of the measurement.

## Unjudged is a policy, and there is no default

Every real judgment set is a pool. Somebody ran a set of systems, took the top of each, and judged what came back. Documents outside that pool were never looked at, and what you do with them changes who wins.

`unjudged: 'irrelevant'` scores an unjudged document as gain 0, which is what trec_eval does. It is unbiased when the pool covered the system you are scoring. When the pool was built from the older system, every genuinely novel document the newer system finds is charged as a miss.

`unjudged: 'condensed'` removes unjudged documents from the ranking before ranks are assigned, which is Sakai's condensed list. It removes the pool bias and introduces a different one: a system whose list is mostly unjudged has its few judged relevant documents promoted to the top of a much shorter list.

There is no default for this option. `evaluateRun` throws if you leave it out, and the message says why.

## The same data, two conclusions

Eight topics, two relevant documents each, cutoff 10 shortened here to 5. The pooled system returns judged documents only. The novel system finds three documents on each of six topics that nobody ever judged.

```
qrels:  rel1=1  rel2=1  n1=0  n2=0  n3=0
pooled: rel1  n1  rel2  n2  n3
novel:  u1  rel1  u2  rel2  u3        (u documents are unjudged)
```

| policy      | novel  | pooled | winner |
| ----------- | ------ | ------ | ------ |
| irrelevant  | 0.6509 | 0.9197 | pooled |
| condensed   | 1.0000 | 0.9197 | novel  |

Both differences clear a paired randomization test at alpha 0.05. Same runs, same judgments, opposite published conclusion, and the only thing that changed is a policy the caller chose. `policySensitivity` runs both and reports it:

```ts
const check = policySensitivity(novel, pooled, qrels, { k: 5, metric: 'ndcg' });
check.signFlips;   // true
check.verdict;     // 'inconclusive'
check.explanation; // names both numbers and the 77.5 percent mean judged fraction behind them
```

The result is not that one policy is right. It is that this judgment set cannot separate these two systems, and the fix is more judging rather than a different metric. `judgedAtK` is reported from the raw ranking under both policies, because measuring it after condensing would return 1.0 by construction and hide the exact thing it exists to show.

bpref sits in the same result as a cross check. It looks only at judged documents, so it does not move when the policy changes: 1.0 for the novel system and 0.75 for the pooled one under either setting. When bpref and nDCG disagree about who is ahead, the disagreement is about the pool and not about the systems.

## Ties are a range, not a number

A run that assigns two documents the same score has said it has no preference between them. Something still has to put one of them first. trec_eval breaks ties by document identifier, descending, so the reported metric depends on how the documents happen to be named and two tools scoring the same file disagree. Sorting by input order instead makes it depend on the order rows were written.

This module keeps the ambiguity and reports it. Every metric comes back as `{ expected, min, max }` over the orders inside each tie group, computed in closed form rather than sampled:

- **Expected DCG** uses the fact that each slot in a group is equally likely to hold any member, so a group contributes its mean gain times the sum of the discounts over the slots it occupies.
- **Bounds** come from the rearrangement inequality. Discounts fall with rank, so the best case pairs the largest gains with the earliest slots and the worst case pairs the smallest ones with them.
- **Expected reciprocal rank** enumerates the offset of the first relevant document inside the first group that contains one, weighted by the probability that a uniformly random order puts it there.
- **Expected relevant count at k** handles the group the cutoff cuts through, where the number of relevant documents that land inside k follows a hypergeometric range.

One relevant document inside a three way tie that the cutoff splits at rank 3:

```
rank 1     top      gain 0
ranks 2-4  rel x y  one relevant, tied, cutoff at 3
```

recall is `{ expected: 0.667, min: 0, max: 1 }`, reciprocal rank is `{ expected: 0.2778, min: 0, max: 0.5 }` and nDCG is `{ expected: 0.3770, min: 0, max: 0.6309 }`. Reporting any single one of those as the score is a choice the evaluator made rather than something the system earned. `tieAmbiguousTopics` lists the affected topics, and `requireTieStability` throws when the spread is wider than you are willing to publish.

Renaming the documents does not change any of these numbers, and neither does shuffling the order the rows were supplied in. There are tests for both.

## Denominators are part of the result

nDCG is undefined for a topic with no positive gain, recall is undefined for a topic with no relevant document, and bpref is undefined for a topic with nothing judged non relevant. Returning 0 in those cases reads as a measured failure rather than a missing denominator, so they come back as `null` with a note on the topic explaining which mean the topic was dropped from.

Because the metrics drop topics for different reasons, `denominators` reports each count separately. A mean nDCG over 47 topics and a mean nDCG over 50 are different quantities.

A topic that is judged but that the run never answered is the same problem one level up. Charging it as a zero and dropping it from the mean give different answers, and the gap grows with the number of missing topics, so `missingTopics` has no safe default either: it is `'error'` until you pick `'zero'` or `'skip'`.

## Paired tests over topics

`compareRuns` matches the two runs by topic identifier and refuses to proceed if the topic sets differ. The topic is the sampling unit, so the significance test is Fisher's paired randomization test over per topic differences, and the bootstrap resamples topics rather than documents.

- For 20 topics or fewer the randomization test enumerates all 2^n sign assignments, so the p value is exact and no seed is involved. Above that it samples with a seeded generator, so the same command prints the same number twice.
- Sampled p values use the add one correction of Phipson and Smyth. A finite sample that happens to draw no extreme assignment must not report p equal to 0.
- A single topic can never reach significance, which falls out of the enumeration rather than being special cased.
- `tieRobust` reports whether the sign of the difference survives the worst tiebreak for one run against the best tiebreak for the other. A lead that only exists on average across coin flips is not a lead.

## From files, and from CI

Runs and judgments mostly exist as files, so there are readers for the two layouts people actually have. `parseTrecQrels` and `parseTrecRun` read the TREC four and six column text formats. `parseJsonlQrels` and `parseJsonlRun` read JSON Lines, one record per line, under this module's field names or the ones the Python tooling writes: `query_id`, `doc_id`, `relevance`, and the hyphenated `query-id` and `corpus-id` of BEIR.

```ts
const qrels = buildQrels(parseJsonlQrels(readFileSync('qrels.jsonl', 'utf8')));
const run = buildRun(parseJsonlRun(readFileSync('run.jsonl', 'utf8')));
```

The JSON Lines readers are strict in the same places the rest of the module is. A row with both `topic` and `query_id` is refused, because the two may not agree. A judgment file whose grade column is called `score` is refused, because that is the shape of a run and a run passed as the judgments would otherwise parse. An integer identifier becomes its decimal string, since that is what the same identifier is in a TREC file, and a quoted grade is an error rather than a coercion.

The same thing runs as a command, which is how it ends up in a pipeline. Output is one JSON document on stdout.

```bash
npx retrieval-eval-stats evaluate --qrels qrels.txt --run run.txt --k 10 --unjudged irrelevant

npx retrieval-eval-stats compare --qrels qrels.txt --run candidate.jsonl --baseline main.run \
  --k 10 --metric ndcg --fail-on regression
```

`evaluate` requires `--unjudged` for the reason the function does. `compare` does not: leave it out and both policies are scored, and the output carries the `verdict` and `explanation` from `policySensitivity` next to the two paired tests. `--fail-on regression` exits 1 when the candidate is significantly worse than the baseline under any policy that was scored. `--fail-on inconclusive` also exits 1 when the two policies disagree, for the pipeline that would rather stop than merge on a number the judgments cannot support.

Exit code 2 is kept for input that was refused: a malformed file, a topic the run never answered, an option that is missing. The message on stderr starts with the same stable code the thrown error carries. A regression and an unscoreable file are different failures and a CI log should not make you read prose to tell them apart.

`examples/ci-gate.sh` runs a two conclusions case like the one above against the files in `examples/`, a TREC baseline and a JSON Lines candidate, and exits 1 with `"verdict": "inconclusive"`.

## Known limitations

**Ties are treated as uniformly random, and that is a model.** A production system usually breaks ties with something, even if it is insertion order, and that something may correlate with relevance. The expected value assumes it does not. The `min` and `max` bounds hold regardless.

**bpref with ties uses an expected count, not an expected bpref.** The per document term is capped, so feeding the expected number of non relevant documents above a relevant one through the term is not identical to averaging the term over orders. The two agree when tie groups are homogeneous, and the difference is small otherwise, but it is an approximation and nDCG, recall, MRR and precision are not.

**Precision divides by k, always.** A run that returns four documents scores precision at 10 out of ten slots. Dividing by the length of the run instead would reward a system for returning less, and under the condensed policy it would reward a system for having more of its list unjudged. If you want the other convention, `retrievedInTopK` is on every topic result.

**Scores are compared for exact equality when forming tie groups.** Two documents at 0.30000000000000004 and 0.3 are two groups, not one. Rounding scores before building the run is a decision with consequences for the metric, so it is left to the caller rather than applied silently with an epsilon nobody chose.

**Only two unjudged policies are implemented.** There is no bpref-10, no inferred nDCG and no rank biased precision. Those metrics estimate the effect of incomplete judgments with different assumptions, and this module reports the disagreement between the two simple policies instead of modelling its way out of it.

**Everything is in memory and single threaded.** A run of a few million rows is fine. A hundred million is not what this is for.

## Test

```bash
npm install
npm test   # 121 tests: ideal DCG, unjudged policies, tie bounds, denominators, paired tests, file readers, CLI
```

## License

MIT
