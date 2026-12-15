# Changelog

All notable changes to evalwatch. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [semantic versioning](https://semver.org/), and before 1.0 a minor version may change the API.

## [Unreleased]

### Added

- Golden test sets in JSONL, JSON or YAML, with a validator that reports every problem and its location (`evalwatch validate`).
- Runner for a Python function or an HTTP endpoint, recording output, latency, tokens and cost per case (`evalwatch run`). No built-in prices: costs come from your own price file.
- Deterministic scorers: exact (with JSON comparison for tool calls), contains, regex, JSON and JSON Schema, recall@k, MRR (`evalwatch score`).
- LLM-as-judge scorer with YAML rubrics, labelled examples, reasoning before the verdict, majority vote over samples (ties fail), and token and cost totals. Anthropic and OpenAI adapters as optional extras; any OpenAI-compatible server through `--judge-base-url`.
- Reply cache in SQLite, keyed on model, prompt, schema and sample number.
- Judge agreement check against human labels: TPR and TNR with Wilson intervals, balanced accuracy, Cohen's kappa, and every disagreement (`evalwatch agreement`).
- Claim-level groundedness check (supported, contradicted, not mentioned) with a verbatim-evidence check in code, plus a free lexical baseline.
- Regression gate comparing two score reports case by case, with an exact McNemar test and three gates: `significant`, `any` and `max-drop` (`evalwatch compare`). Markdown for PR comments and job summaries, and JSON.
- Reports: single-file HTML, Markdown and JUnit XML (`evalwatch report`).
- Production tracing to SQLite with `@tracer.trace`, for sync and async functions, with redaction, metrics-only mode and sampling; `evalwatch traces summary` and `export`.
- Demo: a 50-question golden set over a fictional help center, a BM25 bot and a regressing pull request, with published, test-checked results.
- Example GitHub Actions workflow that gates pull requests and keeps one PR comment up to date.
