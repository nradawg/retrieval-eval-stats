#!/usr/bin/env bash
# The README's "same data, two conclusions" case as a CI step. Run from the repository root after `npm run build`.
# Exit code 1 here is the point: the two unjudged policies disagree about which system is ahead.
set -u
node dist/bin.js compare \
  --qrels examples/qrels.txt \
  --run examples/novel.jsonl \
  --baseline examples/pooled.run \
  --k 5 \
  --fail-on inconclusive
echo "exit code: $?"
