"""Run the whole demo and write the results the README quotes.

    uv run python examples/demo/run_demo.py

Runs the help bot's main branch and its pull request over the 50-question golden set,
scores both, compares them with the regression gate, and writes everything to
examples/demo/results/: the runs, the scores, HTML reports, the comparison as Markdown and
JSON, and RESULTS.md with the tables. No API key needed.

With a judge model it also scores answers with an LLM judge and checks groundedness,
writing to examples/demo/results/judged/ instead. A free local model works; this is how
the published judged results were made (replies are cached in .evalwatch/):

    llama-server -m Qwen3.5-9B-Q4_K_M.gguf --port 8080 --jinja --reasoning-budget 0 \\
        --temp 0 --seed 0
    uv run --extra openai python examples/demo/run_demo.py \\
        --judge-model openai:qwen3.5-9b-q4 --judge-base-url http://127.0.0.1:8080/v1

A hosted model works the same way, e.g. ``--judge-model anthropic:claude-sonnet-5-5``
with ANTHROPIC_API_KEY set.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from evalwatch import (  # noqa: E402
    CachedModel,
    CallableTarget,
    Groundedness,
    LLMJudge,
    build_report,
    compare,
    load_dataset,
    load_rubric,
    load_run,
    load_scores,
    run,
    score,
)
from evalwatch.scorers import Contains, RecallAtK, ReciprocalRank  # noqa: E402
from examples.demo import helpbot  # noqa: E402

DEMO = Path(__file__).resolve().parent
OUT = DEMO / "results"
VERSIONS = {"main": helpbot.answer, "pr": helpbot.answer_pr}
TITLES = {"main": "Help bot: main branch", "pr": "Help bot: pull request"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--judge-model", help="anthropic:MODEL or openai:MODEL (optional)")
    parser.add_argument(
        "--judge-base-url", help="OpenAI-compatible server for openai:MODEL, e.g. a local model"
    )
    parser.add_argument(
        "--results-only",
        action="store_true",
        help="rebuild RESULTS.md and the comparison from the saved files, without rescoring",
    )
    args = parser.parse_args()
    if args.results_only:
        return _rebuild(OUT / "judged" if args.judge_model else OUT)

    dataset = load_dataset(DEMO / "golden.yaml")
    out = OUT / "judged" if args.judge_model else OUT
    out.mkdir(exist_ok=True)
    model = None
    if args.judge_model:
        model = CachedModel(
            _model(args.judge_model, args.judge_base_url), ROOT / ".evalwatch" / "cache.sqlite"
        )

    reports = {}
    for version, fn in VERSIONS.items():
        # Fresh scorers per version, so each one's judge usage counts only its own calls.
        scorers = [RecallAtK(3), ReciprocalRank(), Contains(mode="any")]
        if model is not None:
            scorers += [
                LLMJudge(load_rubric(DEMO / "key_facts.yaml"), model),
                Groundedness(model),
            ]
        result = run(dataset, CallableTarget(fn), concurrency=1)
        result.save(out / f"{version}.json")
        started = time.perf_counter()
        scores = score(result, dataset, scorers, concurrency=4 if args.judge_model else 1)
        scores.metadata["run"] = _summary(result)
        if args.judge_model:
            judges = [s for s in scorers if hasattr(s, "usage")]
            scores.metadata["judges"] = {
                "model": args.judge_model,
                "scoring_seconds": round(time.perf_counter() - started, 1),
                **{s.name: s.usage.as_dict() for s in judges},
            }
        scores.save(out / f"{version}.scores.json")
        report = build_report(scores, run=result, dataset=dataset, title=TITLES[version])
        (out / f"{version}.html").write_text(report.to_html(), encoding="utf-8")
        reports[version] = report
        print(f"{version}: {scores.format().splitlines()[1:]}")

    comparison = compare(reports["main"].scores, reports["pr"].scores)
    (out / "comparison.md").write_text(comparison.to_markdown(), encoding="utf-8")
    (out / "comparison.json").write_text(json.dumps(comparison.as_dict(), indent=2) + "\n")
    (out / "RESULTS.md").write_text(_results(reports, comparison), encoding="utf-8")
    if args.judge_model:
        print(_judge_notes(reports))
    print(comparison.format(max_cases=5))
    print(f"wrote {out.relative_to(ROOT)}/")
    return 0


def _rebuild(out: Path) -> int:
    dataset = load_dataset(DEMO / "golden.yaml")
    reports = {}
    for version in VERSIONS:
        scores = load_scores(out / f"{version}.scores.json")
        result = load_run(out / f"{version}.json")
        reports[version] = build_report(scores, run=result, dataset=dataset, title=TITLES[version])
    comparison = compare(reports["main"].scores, reports["pr"].scores)
    (out / "comparison.md").write_text(comparison.to_markdown(), encoding="utf-8")
    (out / "comparison.json").write_text(json.dumps(comparison.as_dict(), indent=2) + "\n")
    (out / "RESULTS.md").write_text(_results(reports, comparison), encoding="utf-8")
    print(f"rebuilt {out.relative_to(ROOT)}/RESULTS.md")
    return 0


def _model(spec: str, base_url: str | None = None):  # type: ignore[no-untyped-def]
    provider, _, name = spec.partition(":")
    if provider == "anthropic":
        from evalwatch import AnthropicModel

        return AnthropicModel(name)
    if provider == "openai":
        from evalwatch import OpenAIModel

        return OpenAIModel(name, base_url=base_url)
    raise SystemExit(f"unknown provider {provider!r}")


def _summary(result) -> dict:  # type: ignore[no-untyped-def]
    from dataclasses import asdict

    return asdict(result.summary())


def _results(reports, comparison) -> str:  # type: ignore[no-untyped-def]
    main, pr = reports["main"], reports["pr"]
    lines = [
        "# Demo results",
        "",
        "Generated by `examples/demo/run_demo.py`. Do not edit by hand.",
        "",
        f"Golden set: {len(main.cases)} questions over a 24-article help center "
        "(`examples/demo/golden.yaml`, `corpus.jsonl`).",
        "",
        "## Main branch vs pull request",
        "",
        "| scorer | main | pull request | change | p | gate |",
        "|---|--:|--:|--:|--:|---|",
    ]
    for d in comparison.scorers:
        lines.append(
            f"| `{d.scorer}` | {_pct(d.baseline_rate)} | {_pct(d.candidate_rate)} | "
            f"{_pts(d.delta)} | {d.p_value:.3f} | {d.status} |"
        )
    lines += [
        "",
        f"**Gate verdict:** {comparison.headline()}.",
        "",
        "## By question type",
        "",
        "| tag | questions | main recall@3 | PR recall@3 | main answer | PR answer |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    pr_tags = {t: rates for t, _, rates in pr.by_tag()}
    for tag, n, rates in main.by_tag():
        if tag not in ("direct", "paraphrase"):
            continue
        other = pr_tags[tag]
        lines.append(
            f"| {tag} | {n} | {_pct(rates['recall@3'])} | {_pct(other['recall@3'])} | "
            f"{_pct(rates['contains-any'])} | {_pct(other['contains-any'])} |"
        )
    lines += ["", "## Latency", ""]
    for name, rep in reports.items():
        run_summary = rep.run_summary()
        lines.append(
            f"- {name}: p50 {run_summary['latency_p50_ms']:.2f} ms, "
            f"p95 {run_summary['latency_p95_ms']:.2f} ms, {run_summary['errors']} errors"
        )
    if any(s.startswith("judge:") for s in main.scores.scorers):
        lines += ["", _judge_notes(reports)]
    else:
        lines += [
            "",
            "LLM-judge and groundedness results are not included: this run used no judge "
            "model. Run with `--judge-model` to add them.",
        ]
    return "\n".join(lines) + "\n"


def _judge_notes(reports) -> str:  # type: ignore[no-untyped-def]
    """Who judged, what it took, and how often the judge agreed with the key-fact check."""
    lines = [
        "## Judge",
        "",
        "A free local model, Qwen3.5-9B (4-bit GGUF) under llama.cpp at temperature 0, on an "
        "M1 Pro laptop. Two runs from an empty cache gave identical verdicts. Pull-request "
        "answers identical to main's are served from the cache.",
        "",
    ]
    for name, rep in reports.items():
        meta = rep.scores.metadata.get("judges", {})
        lines.append(
            f"- {name}: judged by `{meta.get('model')}` in {meta.get('scoring_seconds')} s"
        )
        for scorer, usage in meta.items():
            if isinstance(usage, dict):
                lines.append(
                    f"  - `{scorer}`: {usage.get('calls')} calls ({usage.get('cached')} cached), "
                    f"{usage.get('errors')} errors, "
                    f"{usage.get('input_tokens')} tokens in, {usage.get('output_tokens')} out"
                )
    lines += [
        "",
        "Agreement between the judge and the key-fact check (`contains-any`), where both "
        "scored. This is a sanity check, not accuracy: neither is ground truth.",
        "",
        "| version | both pass | both fail | judge only | key fact only |",
        "|---|--:|--:|--:|--:|",
    ]
    for name, rep in reports.items():
        judge = next(s for s in rep.scores.scorers if s.startswith("judge:"))
        counts = [0, 0, 0, 0]
        for case in rep.scores.cases:
            j, k = case[judge].passed, case["contains-any"].passed
            if j is None or k is None:
                continue
            counts[0 if j and k else 1 if not j and not k else 2 if j else 3] += 1
        lines.append(f"| {name} | " + " | ".join(map(str, counts)) + " |")
    lines += [
        "",
        "The bot answers with a sentence copied verbatim from a retrieved passage, so every "
        "answer is grounded by construction and every groundedness failure is a false alarm "
        "by the judge model. That measures the judge, not the bot:",
        "",
    ]
    for name, rep in reports.items():
        scored = [
            c["groundedness"] for c in rep.scores.cases if c["groundedness"].passed is not None
        ]
        alarms = sum(1 for s in scored if not s.passed)
        missed = sum(
            1
            for c in rep.scores.cases
            if c["groundedness"].reason == "answer makes no factual claims"
        )
        lines.append(
            f"- {name}: {_n(alarms, 'false alarm')} in {len(scored)} answers with claims, "
            f"and {_n(missed, 'answer')} it skipped as making no factual claims"
        )
    lines += [
        "",
        'Most of those skips are also judge mistakes: answers such as "Repairs under '
        'warranty are free." do state a fact. A few, such as care advice, are fair skips. '
        "The gate counts an answer that passed before and is skipped now as a regression, "
        "so these misses show up in the groundedness row above.",
    ]
    return "\n".join(lines)


def _n(count: int, word: str) -> str:
    return f"{count} {word}" + ("" if count == 1 else "s")


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def _pts(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:+.0f} pts"


if __name__ == "__main__":
    raise SystemExit(main())
