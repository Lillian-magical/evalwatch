# Case study: a harmless-looking retriever change

Every number on this page comes from [`examples/demo/run_demo.py`](../examples/demo/run_demo.py); the outputs quoted are the bot's real outputs, saved in [`examples/demo/results/`](../examples/demo/results/).

## The setup

A help-center bot answers customer questions for a fictional outdoor store from 24 help articles. It retrieves passages with BM25 and answers with the best-matching sentence. The golden set has 50 questions, each with the fact a correct answer must state and the article that holds it. 28 are worded like the help pages ("direct"); 22 are phrased the way customers actually write ("paraphrase").

A pull request "simplifies the retriever": it stops prepending article titles to the indexed chunks and drops the small stemmer. The diff is short, tests pass, and in review it looks like a cleanup.

## What evalwatch showed

| scorer | main | pull request | change | p | gate |
|---|--:|--:|--:|--:|---|
| `recall@3` | 84% | 76% | -8 pts | 0.219 | worse, within noise |
| `mrr` | 74% | 56% | -18 pts | 0.004 | regressed (significant) |
| `contains-any` | 52% | 42% | -10 pts | 0.062 | worse, within noise |

Across the three scorers, 19 results flipped from pass to fail and 1 from fail to pass. For ranking, 9 questions got worse and none got better: chance alone would produce that less than 1% of the time (p = 0.004), so the gate failed the pull request. It reported the other two drops without blocking on them.

## Why it broke

The first failing case shows the mechanism:

- Question (q01): *How many days do I have to return an item?*
- Main branch: *You can return most items within 60 days of delivery for a full refund.*
- Pull request: *Refunds are issued to the original payment method within 7 business days after the warehouse receives your return.*

Without stemming, "return" in the question no longer matches "returns" in the article title, and without titles the chunk that holds the answer lost its strongest signal. The bot still answers fluently, still about returns, and wrongly. Nobody reading a few outputs by hand would notice; a 50-case set did, in under a second and at no cost.

## What it also showed about main

The per-tag table matters more than the headline. On the main branch the bot answers 75% of direct questions correctly, but only 23% of paraphrased ones, and the pull request takes paraphrases down to 9%. That is the real work item: the retriever is keyword-bound. A next step would be to add embeddings or query rewriting, then rerun the same set and let the gate say whether it helped.

## Why paired statistics

On 50 cases, an 8-point drop in recall@3 can come from noise: here 5 questions regressed and 1 improved, a net of 4, and with this set size a drop needs at least 6 more regressions than improvements to count at the 5% level. A gate that failed on any drop would block good changes for noise; a gate that looked only at averages would miss real drops on small sets. evalwatch compares the same cases before and after (an exact McNemar test), says when a set is too small to decide, and lets deterministic checks use `--gate any` instead.

## Reproduce it

```bash
uv sync
uv run python examples/demo/run_demo.py
uv run evalwatch compare examples/demo/results/main.scores.json examples/demo/results/pr.scores.json
```
