# evalwatch

Regression tests for RAG and agent apps: golden test sets, LLM-as-judge scoring, claim-level hallucination checks, cost and latency tracking, and a CI gate that blocks changes that made answers worse, without crying wolf on noise.

You changed a prompt, swapped a model, or re-chunked your documents. Did answers get better or worse, and what does it cost now? evalwatch answers that on every pull request, and keeps watching once the app is in production. It is a Python library and CLI: no server, no account, no telemetry.

## What it catches

The [demo](examples/demo/) is a help-center bot over 24 articles, tested on 50 questions. A pull request "simplifies the retriever": it drops article titles from the indexed chunks and stops stemming words. It reads as harmless. evalwatch on the main branch vs the pull request:

| scorer | main | pull request | change | p | gate |
|---|--:|--:|--:|--:|---|
| `recall@3` (right article in top 3) | 84% | 76% | -8 pts | 0.219 | worse, within noise |
| `mrr` (right article ranked first) | 74% | 56% | -18 pts | 0.004 | **regressed (significant)** |
| `contains-any` (answer states the key fact) | 52% | 42% | -10 pts | 0.062 | worse, within noise |

The gate fails the pull request (exit code 1) on the drop that is clearly real, and reports the others without blocking on them. The per-tag breakdown shows where the bot was already weak: it answers 75% of questions phrased like the help pages, but only 23% of paraphrased ones, and the pull request takes that to 9%. Every number here is produced by [`examples/demo/run_demo.py`](examples/demo/run_demo.py) and [`RESULTS.md`](examples/demo/results/RESULTS.md), and a test re-checks them on every push. The [case study](docs/case-study.md) walks through why the change broke retrieval.

![HTML report for the pull request: pass rate and score distribution per scorer, and pass rates per tag](docs/demo-report.png)

### Judged by a free local model

The same comparison with an LLM judge and the claim-level groundedness check added, judged by Qwen3.5-9B running locally under llama.cpp: no API key, no cost, about 16 minutes on an M1 Pro laptop ([results](examples/demo/results/judged/RESULTS.md)).

| scorer | main | pull request | change | p |
|---|--:|--:|--:|--:|
| `judge:key-facts` (answer states the key fact, judged) | 54% | 44% | -10 pts | 0.062 |
| `groundedness` (every claim supported by the retrieved text) | 98% | 86% | -11 pts | 0.062 |

The judge agreed with the plain key-fact check on 49 of 50 main-branch answers. Because this bot copies its answers word for word from the retrieved passages, every groundedness failure is a judge mistake, which gives the local judge's false-alarm rate directly: 1 in 44 answers. Its weak spot was different: it skipped some answers as making "no factual claims" when they plainly did, and the gate counts those as regressions rather than letting them pass. Check any judge against your own labels with `evalwatch agreement` before you rely on it.

## Quickstart

No API key needed. With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/noora-ekramy/evalwatch.git && cd evalwatch
uv sync
uv run python examples/demo/run_demo.py          # runs, scores and compares both versions
uv run evalwatch compare examples/demo/results/main.scores.json examples/demo/results/pr.scores.json
# then open examples/demo/results/pr.html in a browser: the report above
```

For your own app, write a few cases (below), point `evalwatch run` at your function or endpoint, score, and compare. Install the release from GitHub (it is not on PyPI yet; the package name will be `evalwatch-ci`, because `evalwatch` there is an unrelated project):

```bash
pip install "evalwatch-ci @ git+https://github.com/noora-ekramy/evalwatch@v0.1.0"
pip install "evalwatch-ci[openai] @ git+https://github.com/noora-ekramy/evalwatch@v0.1.0"   # judge with a local or OpenAI-compatible model
```

The command and the import are both `evalwatch`.

## Status

**Version 0.1.0, released on GitHub. Built in public.** Everything below works and is tested (260+ tests, CI on Python 3.11 to 3.13). Before 1.0, a minor version may still change the API; see the [changelog](CHANGELOG.md).

| Piece | State |
|---|---|
| Golden test-set format and `evalwatch validate` | Done |
| Runner with per-request latency, tokens and cost (`evalwatch run`) | Done |
| Deterministic scorers: exact, contains, regex, JSON / JSON Schema, recall@k, MRR (`evalwatch score`) | Done |
| LLM-as-judge scoring with a judge-vs-human agreement check (`evalwatch agreement`) | Done |
| Claim-level groundedness / hallucination check, plus a free lexical baseline | Done |
| Regression gate for CI with paired statistics (`evalwatch compare`) and an example GitHub Actions workflow | Done |
| Reports: single-file HTML, Markdown, JUnit XML (`evalwatch report`) | Done |
| Production monitoring: `@tracer.trace` to SQLite, `evalwatch traces summary` / `export` | Done |
| Demo with published results (deterministic scorers) | Done |
| Demo results for the LLM judge and groundedness, with a free local model | Done |
| Contributor guide, changelog, issue templates | Done |
| Release 0.1.0 on GitHub | Done |
| Publish on PyPI as `evalwatch-ci` | Later |

## Test sets

A test set is a list of cases in JSONL, JSON or YAML. Only `id` and `input` are required.

```yaml
name: support-faq
cases:
  - id: return-window
    input: How long do I have to return something?
    expected: 30 days from delivery          # reference answer: string, list of strings, or mapping
    context:                                 # passages a correct answer must be grounded in
      - Items can be returned within 30 days of delivery for a full refund.
    relevant_ids: [policy-returns]           # documents retrieval should return
    tags: [returns]
```

For agents, `input` and `expected` can be mappings, for example the tool call you expect:

```json
{"id": "cancel-order", "input": {"message": "Cancel my order 10433"}, "expected": {"tool": "cancel_order", "args": {"order_id": "10433"}}}
```

Check files before running them. Every problem is reported with its location, not just the first:

```text
$ evalwatch validate golden.jsonl
FAIL golden.jsonl: 3 problems
  - line 1 (id='a'): unknown field 'expcted' (did you mean 'expected'?)
  - line 2: 'id' is required and must be a non-empty string
  - line 3: duplicate id 'a' (first used at line 1)
```

In Python:

```python
from evalwatch import load_dataset

ds = load_dataset("examples/datasets/support_faq.yaml")
returns_only = ds.filter(tags=["returns"])
```

Full examples are in [`examples/datasets/`](examples/datasets/).

## Running a test set

Point evalwatch at your app, either a Python function or an HTTP endpoint, and it calls it once per case. It records the output, latency, tokens and cost for each case and saves the run as JSON.

```text
$ evalwatch run examples/datasets/support_faq.yaml \
    --target examples.support_bot:answer --pricing examples/prices.example.yaml
cases 5, errors 0
latency p50 25 ms, p95 25 ms
tokens in 396, out 83
cost $0.0001
saved  runs/support-faq-2026-12-05T...json
```

That uses a stand-in app bundled in [`examples/support_bot.py`](examples/support_bot.py), so it runs without an API key. For your own app:

```bash
# a Python function: fn(input) -> str | dict | evalwatch.Response
evalwatch run golden.yaml --target myapp.rag:answer --pricing prices.yaml

# a running service: POSTs {"input": ...}, reads JSON back
evalwatch run golden.yaml --url http://localhost:8000/chat --header "Authorization: Bearer $TOKEN"
```

Your function or endpoint can return just the answer, or a dict with `output` plus any of `model`, `usage` (`input_tokens`/`output_tokens`, or OpenAI-style `prompt_tokens`/`completion_tokens`), `retrieved_ids` and `retrieved_context`. Token counts and retrieval results feed the cost numbers and the retrieval scorers.

A case that raises an error is recorded and the run continues; the command exits 1 if any case failed. Use `--tag` to run a subset and `--concurrency` to control parallel requests.

**Prices.** evalwatch ships no built-in prices, because a stale price would make every cost number silently wrong. Put your provider's current prices in a small file (USD per 1M tokens); models without a price are reported as unpriced, never guessed:

```yaml
your-model-name: {input: 0.15, output: 0.60}
```

In Python:

```python
from evalwatch import CallableTarget, load_dataset, load_pricing, run

result = run(
    load_dataset("golden.yaml"), CallableTarget(answer), pricing=load_pricing("prices.yaml")
)
print(result.summary().format())
result.save("runs/baseline.json")
```

## Scoring a run

`evalwatch score` checks a saved run against its test set. These scorers need no model call, so they are free and give the same answer every time:

| Scorer | Passes when |
|---|---|
| `exact` | output equals `expected` (case and whitespace ignored); a mapping `expected` is compared as JSON, for tool calls |
| `contains`, `contains-any` | output contains the `expected` string(s): all of them, or any |
| `regex:PATTERN` | output matches the pattern |
| `json`, `json-schema:FILE` | output is valid JSON, and matches the schema if given |
| `recall@K` | every `relevant_ids` document is in the first K `retrieved_ids` |
| `mrr`, `mrr@K` | the first retrieved document is relevant (mean is the mean reciprocal rank) |

Each failing case is listed with the reason, then a table per scorer. Cases a scorer can't judge, such as a case with no `relevant_ids` for `recall@K`, are counted as skipped, not passed. On the example run from above:

```text
$ evalwatch score runs/baseline.json examples/datasets/support_faq.yaml \
    -s recall@1 -s mrr -s "regex:\d+ (business )?days"
fail   recall@1  return-opened-electronics: found 1/2 in top 1; missing policy-returns
fail   regex:\d+ (business )?days  out-of-scope-medical: no match in 'Sorry, I can only help with orders, returns and shipping.'
scorer                      scored  skipped  pass rate   mean
recall@1                         4        1        75%   0.88
mrr                              4        1       100%   1.00
regex:\d+ (business )?days       5        0        80%   0.80
saved  runs/baseline.scores.json
```

Scores are saved as JSON next to the run. `json-schema` needs the `jsonschema` extra.

In Python, scorers take parameters the CLI doesn't expose, such as a pass threshold:

```python
from evalwatch import Contains, RecallAtK, ReciprocalRank, load_dataset, load_run, score

report = score(
    load_run("runs/baseline.json"),
    load_dataset("golden.yaml"),
    [Contains(threshold=0.5), RecallAtK(5), ReciprocalRank()],
)
print(report.format())
for case_id, s in report.failures():
    print(case_id, s.scorer, s.reason)
```

## Judging free-text answers

"Yes, within 14 days, if all accessories are included." and "You can, as long as it's within two weeks and nothing is missing." say the same thing, and no regex will tell you so. An LLM judge can, if you write down what "good" means. A rubric is a short YAML file:

```yaml
name: correct
criteria: |
  The output answers the question with the same facts as the reference answer:
  numbers, deadlines, conditions and yes/no must all agree. Different wording is fine.
  Fail if any fact in the reference is missing or contradicted.
examples:            # optional, labelled by you
  - output: Yes, opened headphones can be returned.
    verdict: fail
    reasoning: Drops the 14-day limit and the accessories condition.
```

```bash
uv sync --extra anthropic      # or --extra openai
evalwatch score runs/baseline.json golden.yaml \
    -s judge:examples/rubrics/correct.yaml --judge-model anthropic:claude-sonnet-5-5
```

How the judge works, and why:

- **Pass or fail, never 1-10.** Binary verdicts are easier to define, to label and to check; judges are poorly calibrated on fine scales.
- **Reasoning first, verdict last**, and the answer under test is wrapped in tags the judge is told never to take instructions from.
- **`--judge-samples 3`** asks three times and passes on a strict majority. A tie fails, because judges lean lenient.
- **Cached.** Replies are stored in `.evalwatch/cache.sqlite`, keyed on the model, the full prompt (rubric included) and the sample number, so re-scoring costs nothing and any rubric edit is a fresh call. `--no-cache` turns it off.
- **Costed.** Judge tokens and, with `--pricing`, judge cost are printed and saved with the scores.
- A failed judge call marks the case as skipped with the error, never as a pass.

Judging can be free. `--judge-model openai:MODEL --judge-base-url URL` uses any OpenAI-compatible server, such as a local model under llama.cpp (`llama-server -m model.gguf`, then `--judge-base-url http://127.0.0.1:8080/v1`) or Ollama (`http://localhost:11434/v1`); no API key is needed for a local server. For hosted models, keys come from `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`. Whatever the model, check it against your own labels with `evalwatch agreement` before trusting it: small local models are cheaper and usually less reliable judges.

**Check the judge before you trust it.** Label 30 to 100 cases by hand as pass or fail, then:

```bash
evalwatch agreement runs/baseline.scores.json labels.yaml
```

It prints every case where you and the judge disagree, with the judge's reasoning, then accuracy, balanced accuracy, Cohen's kappa, and the true positive and true negative rates with 95% intervals. TNR is the number to watch: the share of bad answers the judge catches. With fewer than 30 labels of either kind it warns that the intervals are too wide to rely on. Fix the rubric using the disagreements, then measure again. Measured agreement numbers for a real judge come with the demo.

## Checking answers against the retrieved context

`-s groundedness` checks that the answer only says what the retrieved passages support, claim by claim. Each failing case is listed with the claims that were contradicted or not found in the context.

1. A model splits the answer into short, self-contained claims ("Returns are free within 30 days" is two).
2. It checks them all at once against the numbered passages your app returned in `retrieved_context`, labelling each **supported**, **contradicted** (a real hallucination) or **not mentioned** (an unsupported leap).
3. evalwatch then checks in code that every "supported" claim quotes its evidence word for word from the cited passage, and downgrades it if not. Judges lean lenient; this keeps them honest for free.

The score is the share of supported claims; a case passes when all are supported. An answer with no factual claims, such as a refusal, is skipped rather than scored as perfect. Per-claim verdicts are saved in the scores file. Use `groundedness:reference` to check against the test case's own `context` instead.

`-s lexical-groundedness` is a free baseline with no model call: the share of each sentence's content words found in the context. It can't see that "cannot be returned" contradicts "can be returned", so use it as a cheap smoke test, not a hallucination detector.

## Blocking regressions in CI

`evalwatch compare` checks a change against a baseline, case by case, and exits 1 when it made things worse:

```bash
evalwatch compare evals/baseline.scores.json runs/candidate.scores.json --markdown "$GITHUB_STEP_SUMMARY"
```

Comparing two averages is how eval gates cry wolf: a judge that scores the same answer 0.83 today and 0.78 tomorrow blocks a release that changed nothing. So evalwatch pairs each case with itself. A case that passed in the baseline and fails now is a **regression**, the reverse is an **improvement**, and an exact McNemar test on those flips says whether the change is bigger than chance. It also tells you how small a drop your test set can detect at all.

A check can't pass by disappearing: a case that passed in the baseline and is now skipped (say, retrieval came back empty, or every judge call failed) or missing from the candidate run counts as a regression, and so does a scorer that no longer runs at all, unless you choose the scorers with `-s`.

Pick a gate with `--gate`:

| Gate | Fails when | Use for |
|---|---|---|
| `significant` (default) | a scorer has more regressions than improvements, with p < 0.05 | anything a model judges, where single flips can be noise |
| `any` | any case regresses | deterministic checks such as exact tool calls, where a flip is never noise |
| `max-drop` | a pass rate drops by more than `--max-drop` points (default 5) | a simple tolerance |

Here a pull request makes the example bot "cheaper" by keeping only its top retrieved passage ([`answer_top1`](examples/support_bot.py)). The bot now tells customers they can return opened headphones within 30 days, when the policy says 14:

```text
$ evalwatch compare runs/answer.scores.json runs/answer_top1.scores.json
PASS: 1 regression, 0 improvements; gate 'significant'
scorer                paired  baseline  candidate   change     p  status
recall@2                   4      100%        75%  -25 pts  1.00  worse, within noise
mrr                        4      100%       100%    0 pts  1.00  unchanged
lexical-groundedness       4      100%       100%    0 pts  1.00  unchanged
regressed  recall@2  return-opened-electronics: found 1/2 in top 2; missing policy-electronics
note   with 4 paired cases no drop can be statistically significant (it takes 6 more regressions than improvements); add cases, or use --gate any for checks that never flip by chance

$ evalwatch compare runs/answer.scores.json runs/answer_top1.scores.json --gate any
FAIL: 1 regression, 0 improvements (recall@2 regressed (1 case)); gate 'any'
...
```

Two things to notice. Five cases are too few for the statistical gate, and it says so instead of pretending; retrieval recall is deterministic, so `--gate any` is the right gate for it here. And `lexical-groundedness` stays at 100%: the wrong answer is copied word for word from a real, but wrong, passage. Catching that takes a judge with a reference answer. This exact comparison runs in this repo's CI on every push.

Cost and latency changes are printed too, for information only; they never fail the gate. `--markdown` appends a report for a PR comment or the job summary (with a hidden marker so a bot can update one comment instead of adding new ones), and `--json` saves the comparison.

A ready-to-copy GitHub Actions workflow that runs your golden set on every pull request, caches judge replies, gates, and keeps one PR comment up to date is in [`examples/ci/evalwatch.yml`](examples/ci/evalwatch.yml). To accept an intended change, commit its scores as the new baseline.

## Reports

```bash
evalwatch report runs/candidate.scores.json --dataset golden.yaml          # -> runs/candidate.scores.html
evalwatch report runs/candidate.scores.json --markdown "$GITHUB_STEP_SUMMARY" --junit junit.xml
```

- **HTML**: one self-contained file with no external CSS, fonts or scripts, so it opens offline and works as a CI artifact. It shows a card per scorer with its pass rate and score distribution, latency, tokens and cost, pass rates per tag, and every failing case with its input, reference answer, output, retrieved documents and each scorer's reason. Groundedness failures list every claim with its label and the quoted evidence. It follows the system's light or dark mode.
- **Markdown**: the same summary for a job summary or PR comment.
- **JUnit XML**: each case becomes a test, one suite per scorer, so GitLab, Jenkins and CircleCI show results in their own test views.

The run file next to the scores file is picked up automatically, for the outputs and latency.

## Watching production

Tests cover the questions you thought of. Decorate the function your app calls in production to record real ones:

```python
from evalwatch import Tracer, load_pricing

tracer = Tracer(".evalwatch/traces.sqlite", pricing=load_pricing("prices.yaml"))


@tracer.trace
def answer(question: str) -> dict:  # same return shapes as a target; returned untouched
    ...
```

Each call is stored in a local SQLite file with its input, output, latency, model, tokens, cost, retrieved documents and any exception (re-raised unchanged). `async def` works too. Recording can never break your app: if a trace can't be written, the call still returns and the problem is logged once. Use `redact=` to scrub the input, the output and each retrieved passage before they are stored, `capture_content=False` to keep only timings, tokens, cost and errors, and `sample_rate=0.1` to record one call in ten. Nothing leaves the machine.

```bash
evalwatch traces summary --since 24h
# support.answer: 1840 calls, 3 errors, latency p50 ..., p95 ..., tokens ..., cost ...

evalwatch traces export --since 24h --run runs/live.json --dataset runs/live.jsonl --sample 200
evalwatch score runs/live.json runs/live.jsonl -s groundedness --judge-model anthropic:claude-sonnet-5-5
evalwatch report runs/live.scores.json --dataset runs/live.jsonl
```

The export turns traffic into a run and a test set, so every scorer, report and gate works on real usage. Groundedness needs no reference answer, which makes it the natural check for live traffic. Add `expected` answers to the exported cases you care about and they become part of your golden set.

## When to use something else

evalwatch is deliberately small. Other tools are a better fit when:

- you want a hosted dashboard, team review queues and experiment history: Braintrust, LangSmith or Langfuse;
- you want side-by-side prompt and model matrices, or red-teaming: promptfoo;
- you want dozens of ready-made metrics inside pytest: DeepEval;
- you need RAG metrics as a library inside your own pipeline: RAGAS.

evalwatch fits when you want a pip-installable gate that runs in your CI, keeps data on your machines, and gives you a verdict you can trust on a 50-case set.

## Limitations

- With few cases, small real drops can't be told apart from noise. The gate says so and tells you how big a drop the set can detect; `--gate any` suits deterministic checks.
- Judges and groundedness are only as good as the model and the rubric. Measure agreement with your own labels before relying on them; the verbatim-evidence check catches some lenient "supported" verdicts, not all.
- The lexical groundedness baseline can't see negations or swapped numbers.
- Multi-turn conversations and agent trajectories are scored on the final output only, for now.
- In async apps, recording a trace is a short synchronous SQLite write on the event loop; use `sample_rate` on very hot paths.

## Development

```bash
git clone https://github.com/noora-ekramy/evalwatch.git
cd evalwatch
uv sync
uv run pytest                 # never calls a paid API
uv run pytest -m live         # optional: real judge calls, needs a provider key
uv run evalwatch --version
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to add a scorer and what a pull request needs, and [CHANGELOG.md](CHANGELOG.md) for what has changed.

evalwatch sends no telemetry. The only network calls are to your app and, if you use a judge, to the model provider you choose.

## License

MIT
