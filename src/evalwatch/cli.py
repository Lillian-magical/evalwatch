"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from evalwatch import __version__
from evalwatch.agreement import agreement, load_labels
from evalwatch.compare import GATES, compare
from evalwatch.dataset import DatasetError, load_dataset
from evalwatch.groundedness import Groundedness
from evalwatch.judge import LLMJudge, load_rubric
from evalwatch.llm import AnthropicModel, CachedModel, ChatModel, OpenAIModel
from evalwatch.monitor import load_traces, parse_since, summarize, traces_to_dataset, traces_to_run
from evalwatch.pricing import PricingError, PricingTable, load_pricing
from evalwatch.report import build_report
from evalwatch.runner import format_ms, load_run, run
from evalwatch.scorers import Scorer, load_scores, parse_scorer, score
from evalwatch.target import CallableTarget, HttpTarget, Target, TargetError, load_callable


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalwatch",
        description="Evals and monitoring for RAG and agent pipelines.",
    )
    parser.add_argument("--version", action="version", version=f"evalwatch {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    validate = commands.add_parser(
        "validate",
        help="check that test-set files are well formed",
        description="Check that test-set files are well formed. Exits 1 if any file has problems.",
    )
    validate.add_argument("paths", nargs="+", metavar="FILE", help=".jsonl, .json, .yaml or .yml")
    validate.add_argument(
        "--json",
        action="store_true",
        help="print problems as a JSON list instead of text",
    )

    run_cmd = commands.add_parser(
        "run",
        help="run a test set against your app and record outputs, latency, tokens and cost",
        description=(
            "Run every case in a test set against a target and save the results as JSON. "
            "Exits 1 if any case raised an error."
        ),
    )
    run_cmd.add_argument("dataset", metavar="DATASET", help="test-set file")
    where = run_cmd.add_mutually_exclusive_group(required=True)
    where.add_argument(
        "--target", metavar="MODULE:FUNCTION", help="Python function to call with each input"
    )
    where.add_argument("--url", help="HTTP endpoint to POST each input to as JSON")
    run_cmd.add_argument(
        "--header",
        action="append",
        default=[],
        metavar="'NAME: VALUE'",
        help="extra HTTP header for --url (repeatable)",
    )
    run_cmd.add_argument("--pricing", metavar="FILE", help="model prices (YAML or JSON)")
    run_cmd.add_argument("--concurrency", type=int, default=4, help="parallel requests (default 4)")
    run_cmd.add_argument(
        "--tag", action="append", default=[], help="only run cases with this tag (repeatable)"
    )
    run_cmd.add_argument(
        "--out", metavar="FILE", help="where to save results (default runs/<dataset>-<time>.json)"
    )

    score_cmd = commands.add_parser(
        "score",
        help="score a saved run with deterministic checks (exact, regex, JSON, retrieval)",
        description=(
            "Score a run saved by `evalwatch run` against its test set, print pass rates and "
            "the cases that failed, and save the scores as JSON."
        ),
    )
    score_cmd.add_argument("run_file", metavar="RUN", help="run file from `evalwatch run`")
    score_cmd.add_argument("dataset", metavar="DATASET", help="the test set the run used")
    score_cmd.add_argument(
        "-s",
        "--scorer",
        action="append",
        required=True,
        metavar="SPEC",
        help=(
            "exact, contains, contains-any, regex:PATTERN, json, json-schema:FILE, "
            "recall@K, mrr, mrr@K, lexical-groundedness, judge:RUBRIC_FILE, "
            "groundedness, groundedness:reference (repeatable)"
        ),
    )
    score_cmd.add_argument(
        "--out", metavar="FILE", help="where to save scores (default <RUN>.scores.json)"
    )
    judge = score_cmd.add_argument_group("model-graded scorers (judge:RUBRIC_FILE, groundedness)")
    judge.add_argument(
        "--judge-model",
        metavar="PROVIDER:MODEL",
        default=os.environ.get("EVALWATCH_JUDGE_MODEL"),
        help="anthropic:MODEL or openai:MODEL (default: $EVALWATCH_JUDGE_MODEL)",
    )
    judge.add_argument(
        "--judge-base-url", metavar="URL", help="OpenAI-compatible server for openai:MODEL"
    )
    judge.add_argument(
        "--judge-samples", type=int, default=1, help="ask N times, pass on majority (default 1)"
    )
    judge.add_argument(
        "--no-cache", action="store_true", help="don't reuse judge replies from .evalwatch/"
    )
    judge.add_argument("--pricing", metavar="FILE", help="model prices, to show judge cost")
    judge.add_argument(
        "--concurrency", type=int, default=4, help="cases scored at once (default 4)"
    )

    agree = commands.add_parser(
        "agreement",
        help="check how often a judge agrees with human pass/fail labels",
        description=(
            "Compare a scorer's verdicts in a saved score report with human labels: "
            "accuracy, true positive and negative rates, Cohen's kappa, and every "
            "disagreement."
        ),
    )
    agree.add_argument("scores_file", metavar="SCORES", help="file from `evalwatch score`")
    agree.add_argument(
        "labels", metavar="LABELS", help="case id -> pass/fail, as YAML, JSON or JSONL"
    )
    agree.add_argument(
        "-s", "--scorer", help="scorer to check (default: the only judge in the report)"
    )

    cmp = commands.add_parser(
        "compare",
        help="regression gate: compare a candidate's scores with a baseline's",
        description=(
            "Compare two score reports of the same test set case by case. Exits 1 if the "
            "gate finds a regression, 0 otherwise, 2 on a usage error."
        ),
    )
    cmp.add_argument("baseline", metavar="BASELINE", help="scores file of the known-good version")
    cmp.add_argument("candidate", metavar="CANDIDATE", help="scores file of the change")
    cmp.add_argument(
        "--gate",
        choices=GATES,
        default="significant",
        help=(
            "significant: fail on a statistically significant drop (default); "
            "any: fail on any regressed case; max-drop: fail past --max-drop"
        ),
    )
    cmp.add_argument("--alpha", type=float, default=0.05, help="significance level (default 0.05)")
    cmp.add_argument(
        "--max-drop",
        type=float,
        default=5.0,
        metavar="POINTS",
        help="for --gate max-drop: largest allowed pass-rate drop in points (default 5)",
    )
    cmp.add_argument(
        "-s", "--scorer", action="append", help="only gate on these scorers (repeatable)"
    )
    cmp.add_argument(
        "--markdown", metavar="FILE", help="also write Markdown, e.g. $GITHUB_STEP_SUMMARY"
    )
    cmp.add_argument("--json", metavar="FILE", help="also write the comparison as JSON")

    rep = commands.add_parser(
        "report",
        help="write an HTML, Markdown or JUnit report of a scored run",
        description=(
            "Turn a scores file into a single-file HTML report (default), Markdown for a "
            "job summary, or JUnit XML for CI test views. The run file next to the scores "
            "file is picked up automatically for outputs and latency."
        ),
    )
    rep.add_argument("scores_file", metavar="SCORES", help="file from `evalwatch score`")
    rep.add_argument("--dataset", metavar="FILE", help="test set, for inputs, references, tags")
    rep.add_argument("--run", metavar="FILE", help="run file (default: next to SCORES)")
    rep.add_argument("--html", metavar="FILE", help="HTML report (default <SCORES>.html)")
    rep.add_argument(
        "--markdown", metavar="FILE", help="append Markdown, e.g. $GITHUB_STEP_SUMMARY"
    )
    rep.add_argument("--junit", metavar="FILE", help="JUnit XML")
    rep.add_argument("--title", help="report title")

    traces = commands.add_parser(
        "traces",
        help="look at production calls recorded with @tracer.trace",
        description="Summarize or export calls recorded by evalwatch.Tracer.",
    )
    traces_cmds = traces.add_subparsers(dest="traces_command", metavar="<action>", required=True)
    for action, text in (
        ("summary", "calls, errors, latency p50/p95, tokens and cost per traced function"),
        ("export", "write traces as a run and a test set, to score them like any run"),
    ):
        sub = traces_cmds.add_parser(action, help=text, description=text[0].upper() + text[1:])
        sub.add_argument(
            "--db", default=".evalwatch/traces.sqlite", help="trace database (default %(default)s)"
        )
        sub.add_argument("--since", help="only traces since 24h, 7d, 30m or an ISO date")
        sub.add_argument("--name", help="only traces of this function")
        if action == "export":
            sub.add_argument("--run", metavar="FILE", required=True, help="run file to write")
            sub.add_argument(
                "--dataset", metavar="FILE", help="test set to write (.jsonl), inputs only"
            )
            sub.add_argument(
                "--sample", type=int, metavar="N", help="export a random N traces, for review"
            )
            sub.add_argument("--seed", type=int, default=0, help="seed for --sample")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "validate":
        return _validate(args.paths, as_json=args.json)
    if args.command == "run":
        return _run(args)
    if args.command == "score":
        return _score(args)
    if args.command == "agreement":
        return _agreement(args)
    if args.command == "compare":
        return _compare(args)
    if args.command == "report":
        return _report(args)
    if args.command == "traces":
        return _traces(args)
    parser.print_help()
    return 0


_PROBLEM_RE = re.compile(
    r"^(?:line (?P<line>\d+)|case (?P<case>\d+)|top level)"
    r"(?: \(id=(?P<case_id>.*?)\))?: (?P<message>.*)$"
)


def _problem_record(path: str, problem: str) -> dict[str, object]:
    """Split one ``DatasetError.problems`` entry into fields tools can parse.

    Problems without a known location (e.g. ``file not found``) keep the whole text
    in ``message`` and use ``None`` for the location fields.
    """
    match = _PROBLEM_RE.match(problem)
    if match is None:
        return {"file": path, "line": None, "case_id": None, "message": problem}
    raw_id = match.group("case_id")
    return {
        "file": path,
        "line": int(match.group("line")) if match.group("line") else None,
        "case_id": raw_id.strip("'\"") if raw_id is not None else None,
        "message": match.group("message"),
    }


def _validate(paths: Sequence[str], *, as_json: bool = False) -> int:
    failed = 0
    problems: list[dict[str, object]] = []
    for path in paths:
        try:
            dataset = load_dataset(path)
        except DatasetError as exc:
            failed += 1
            if as_json:
                problems.extend(_problem_record(path, p) for p in exc.problems)
            else:
                print(f"FAIL {exc}", file=sys.stderr)
            continue
        if as_json:
            continue
        tags = ", ".join(f"{t} ({n})" for t, n in sorted(dataset.tag_counts().items()))
        summary = f"ok   {path}: {len(dataset)} cases"
        print(f"{summary}; tags: {tags}" if tags else summary)
    if as_json:
        print(json.dumps(problems, indent=2))
    return 1 if failed else 0


def _run(args: argparse.Namespace) -> int:
    try:
        dataset = load_dataset(args.dataset)
        pricing = load_pricing(args.pricing) if args.pricing else PricingTable()
        target = _make_target(args)
    except (DatasetError, PricingError, TargetError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.tag:
        dataset = dataset.filter(tags=args.tag)
        if not len(dataset):
            print(f"error: no cases have all tags {args.tag}", file=sys.stderr)
            return 2
    if args.concurrency < 1:
        print("error: --concurrency must be at least 1", file=sys.stderr)
        return 2

    result = run(dataset, target, pricing=pricing, concurrency=args.concurrency)

    out = args.out or Path("runs") / f"{dataset.name}-{result.started_at.replace(':', '')}.json"
    saved = result.save(out)
    for r in result:
        if not r.ok:
            print(f"error  {r.case_id}: {r.error}", file=sys.stderr)
    print(result.summary().format())
    print(f"saved  {saved}")
    return 1 if result.summary().errors else 0


def _score(args: argparse.Namespace) -> int:
    if args.concurrency < 1 or args.judge_samples < 1:
        print("error: --concurrency and --judge-samples must be at least 1", file=sys.stderr)
        return 2
    try:
        run_result = load_run(args.run_file)
        dataset = load_dataset(args.dataset)
        pricing = load_pricing(args.pricing) if args.pricing else None
        judge_model = None
        scorers: list[Scorer] = []
        for spec in args.scorer:
            if spec.startswith("judge:"):
                judge_model = judge_model or _judge_model(args)
                scorers.append(
                    LLMJudge(
                        load_rubric(spec.removeprefix("judge:")),
                        judge_model,
                        samples=args.judge_samples,
                    )
                )
            elif spec in ("groundedness", "groundedness:reference", "groundedness:retrieved"):
                judge_model = judge_model or _judge_model(args)
                source = spec.partition(":")[2] or "retrieved"
                name = "groundedness" if source == "retrieved" else spec
                scorers.append(Groundedness(judge_model, source=source, name=name))
            else:
                scorers.append(parse_scorer(spec))
        judges = [s for s in scorers if isinstance(s, LLMJudge | Groundedness)]
        report = score(run_result, dataset, scorers, concurrency=args.concurrency)
    except (DatasetError, PricingError, ValueError, ImportError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not report.cases:
        print("error: no case in the run has an id from this test set", file=sys.stderr)
        return 2
    report.metadata["run"] = asdict(run_result.summary())
    for j in judges:
        report.metadata.setdefault("judges", {})[j.name] = {
            "model": j.model.name,
            "samples": getattr(j, "samples", 1),
            **j.usage.as_dict(),
            "cost_usd": j.usage.cost(pricing) if pricing else None,
        }

    for case_id, s in report.failures():
        print(f"fail   {s.scorer}  {case_id}: {s.reason}")
    if report.unmatched:
        print(f"note   {len(report.unmatched)} cases in the run are not in the test set")
    print(report.format())
    for j in judges:
        print(f"judge  {j.name}: {j.usage.format(pricing)}")
        if j.usage.errors:
            print(f"warn   {j.name}: {j.usage.errors} judge calls failed; those cases are skipped")
    run_path = Path(args.run_file)
    out = args.out or run_path.with_name(f"{run_path.stem}.scores.json")
    print(f"saved  {report.save(out)}")
    return 0


def _judge_model(args: argparse.Namespace) -> ChatModel:
    spec = args.judge_model
    if not spec:
        raise ValueError(
            "judge and groundedness scorers need a model: pass --judge-model "
            "anthropic:MODEL or openai:MODEL, or set EVALWATCH_JUDGE_MODEL"
        )
    provider, sep, name = spec.partition(":")
    if not sep or not name:
        raise ValueError(f"--judge-model must look like 'provider:model', got {spec!r}")
    model: ChatModel
    if provider == "anthropic":
        model = AnthropicModel(name)
    elif provider == "openai":
        model = OpenAIModel(name, base_url=args.judge_base_url)
    else:
        raise ValueError(f"unknown judge provider {provider!r}; use anthropic or openai")
    return model if args.no_cache else CachedModel(model)


def _agreement(args: argparse.Namespace) -> int:
    try:
        report = load_scores(args.scores_file)
        labels = load_labels(args.labels)
        name = args.scorer
        if name is None:
            judges = [s for s in report.scorers if s.startswith("judge:")]
            if len(judges) != 1:
                raise ValueError(
                    "the report has "
                    + (f"{len(judges)} judges" if judges else "no judge")
                    + "; pick a scorer with --scorer"
                )
            name = judges[0]
        result = agreement(report, labels, name)
    except (ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for case_id, human, judge, reason in result.disagreements:
        h, j = ("pass" if human else "fail"), ("pass" if judge else "fail")
        print(f"differ {case_id}: human {h}, judge {j}. {reason}")
    print(result.format())
    return 0


def _compare(args: argparse.Namespace) -> int:
    try:
        result = compare(
            load_scores(args.baseline),
            load_scores(args.candidate),
            gate=args.gate,
            alpha=args.alpha,
            max_drop=args.max_drop / 100,
            scorers=args.scorer,
        )
    except (ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(result.format())
    if args.markdown:
        # Append, so it works with $GITHUB_STEP_SUMMARY and other steps' output.
        with open(args.markdown, "a", encoding="utf-8") as f:
            f.write(result.to_markdown())
    if args.json:
        Path(args.json).write_text(json.dumps(result.as_dict(), indent=2) + "\n")
    return 0 if result.passed else 1


def _report(args: argparse.Namespace) -> int:
    scores_path = Path(args.scores_file)
    run_path = Path(args.run) if args.run else _run_next_to(scores_path)
    try:
        scores = load_scores(scores_path)
        run_result = load_run(run_path) if run_path else None
        dataset = load_dataset(args.dataset) if args.dataset else None
    except (DatasetError, ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = build_report(scores, run=run_result, dataset=dataset, title=args.title)
    if args.markdown:
        with open(args.markdown, "a", encoding="utf-8") as f:
            f.write(report.to_markdown())
    if args.junit:
        Path(args.junit).write_text(report.to_junit(), encoding="utf-8")
        print(f"saved  {args.junit}")
    if args.html or not (args.markdown or args.junit):
        out = Path(args.html) if args.html else scores_path.with_suffix(".html")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.to_html(), encoding="utf-8")
        print(f"saved  {out}")
    return 0


def _traces(args: argparse.Namespace) -> int:
    import random

    try:
        since = parse_since(args.since) if args.since else None
        found = load_traces(args.db, since=since, name=args.name)
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not found:
        print("no traces match", file=sys.stderr)
        return 1
    if args.traces_command == "summary":
        for row in summarize(found):
            p50, p95, cost = row["latency_p50_ms"], row["latency_p95_ms"], row["cost_usd"]
            print(
                f"{row['name']}: {row['calls']} calls, {row['errors']} errors, "
                + (
                    f"latency p50 {format_ms(p50)}, p95 {format_ms(p95)}, "
                    if p50 is not None
                    else ""
                )
                + f"tokens in {row['input_tokens']}, out {row['output_tokens']}, "
                + ("cost n/a" if cost is None else f"cost ${cost:.4f}")
            )
            print(f"       {row['first']} to {row['last']}")
        return 0
    if args.sample is not None and args.sample < 1:
        print("error: --sample must be at least 1", file=sys.stderr)
        return 2
    if args.sample is not None and args.sample < len(found):
        found = sorted(
            random.Random(args.seed).sample(found, args.sample), key=lambda t: t.started_at
        )
    run_path = traces_to_run(found).save(args.run)
    print(f"saved  {run_path} ({len(found)} traces)")
    if args.dataset:
        dataset = traces_to_dataset(found)
        out = Path(args.dataset)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for c in dataset:
                item = {"id": c.id, "input": c.input, "tags": list(c.tags), "metadata": c.metadata}
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"saved  {out} ({len(dataset)} cases; add 'expected' to make them golden)")
    return 0


def _run_next_to(scores_path: Path) -> Path | None:
    """``runs/x.scores.json`` was scored from ``runs/x.json``; use it if it is there."""
    name = scores_path.name
    if name.endswith(".scores.json"):
        candidate = scores_path.with_name(name.removesuffix(".scores.json") + ".json")
        if candidate.exists():
            return candidate
    return None


def _make_target(args: argparse.Namespace) -> Target:
    if args.url:
        headers = {}
        for raw in args.header:
            name, sep, value = raw.partition(":")
            if not sep or not name.strip():
                raise TargetError(f"--header must look like 'Name: value', got {raw!r}")
            headers[name.strip()] = value.strip()
        return HttpTarget(args.url, headers=headers)
    # Like `uvicorn app:app`: make modules in the current directory importable.
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    return CallableTarget(load_callable(args.target))


if __name__ == "__main__":
    raise SystemExit(main())
