from __future__ import annotations

import asyncio
import json
import logging
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from evalwatch import (
    PricingTable,
    Response,
    Tracer,
    load_dataset,
    load_run,
    load_traces,
    score,
    traces_to_dataset,
    traces_to_run,
)
from evalwatch.cli import main
from evalwatch.monitor import Trace, parse_since, summarize
from evalwatch.scorers import Regex


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "traces.sqlite"


def ticking_clock(step: float = 0.25):
    t = [0.0]

    def clock() -> float:
        t[0] += step
        return t[0]

    return clock


def test_records_input_output_usage_retrieval_and_cost(db):
    tracer = Tracer(db, pricing=PricingTable({"m": {"input": 1.0, "output": 2.0}}))

    @tracer.trace
    def answer(question: str) -> dict:
        return {
            "output": "30 days",
            "model": "m",
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            "retrieved_ids": ["p1"],
            "retrieved_context": ["Returns within 30 days."],
        }

    assert answer("How long?")["output"] == "30 days"  # return value untouched
    (t,) = load_traces(db)
    assert t.name.endswith("answer")
    assert (t.input, t.output, t.model) == ("How long?", "30 days", "m")
    assert (t.input_tokens, t.output_tokens) == (1000, 500)
    assert t.cost_usd == pytest.approx(0.002)
    assert t.retrieved_ids == ("p1",)
    assert t.retrieved_context == ("Returns within 30 days.",)
    assert t.error is None


def test_latency_uses_the_clock(db):
    tracer = Tracer(db, clock=ticking_clock(0.25))
    tracer.trace(lambda q: "a")("q")
    assert load_traces(db)[0].latency_ms == pytest.approx(250.0)


def test_exceptions_are_recorded_and_reraised_unchanged(db):
    tracer = Tracer(db)

    @tracer.trace(name="rag.answer")
    def answer(q):
        raise TimeoutError("model too slow")

    with pytest.raises(TimeoutError, match="model too slow"):
        answer("q")
    (t,) = load_traces(db)
    assert t.name == "rag.answer"
    assert t.error == "TimeoutError: model too slow"
    assert t.output is None


def test_async_functions(db):
    tracer = Tracer(db)

    @tracer.trace
    async def answer(q):
        await asyncio.sleep(0)
        return Response(output="hi", model="m", input_tokens=3, output_tokens=1)

    assert asyncio.run(answer("q")).output == "hi"
    t = load_traces(db)[0]
    assert (t.output, t.input_tokens) == ("hi", 3)

    @tracer.trace
    async def broken(q):
        raise ValueError("bad")

    with pytest.raises(ValueError):
        asyncio.run(broken("q"))
    assert load_traces(db)[-1].error == "ValueError: bad"


def test_unusual_return_values_and_arguments_are_still_recorded(db):
    tracer = Tracer(db)
    tracer.trace(lambda a, b, k=None: 42)(1, 2, k="x")
    tracer.trace(lambda *, question: ["a", "b"])(question="q")
    first, second = load_traces(db)
    assert first.input == {"args": [1, 2], "kwargs": {"k": "x"}}
    assert first.output == 42
    assert (second.input, second.output) == ("q", ["a", "b"])


def test_monitoring_failure_never_breaks_the_app(tmp_path, caplog):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    tracer = Tracer(blocker / "traces.sqlite")  # parent is a file: cannot be created
    traced = tracer.trace(lambda q: "still works")
    with caplog.at_level(logging.ERROR, logger="evalwatch"):
        assert traced("q") == "still works"
        assert traced("q") == "still works"
    assert sum("could not record a trace" in r.message for r in caplog.records) == 1


def test_redaction_and_metrics_only_mode(db, tmp_path):
    tracer = Tracer(db, redact=lambda v: "[redacted]" if isinstance(v, str) else v)
    tracer.trace(lambda q: {"output": "secret answer", "retrieved_context": ["doc"]})("secret")
    t = load_traces(db)[0]
    assert (t.input, t.output) == ("[redacted]", "[redacted]")
    assert t.retrieved_context == ("[redacted]",)

    metrics_db = tmp_path / "m.sqlite"
    quiet = Tracer(metrics_db, capture_content=False)
    quiet.trace(lambda q: {"output": "x", "usage": {"input_tokens": 5, "output_tokens": 1},
                           "retrieved_context": ["doc"]})("secret")  # fmt: skip
    t = load_traces(metrics_db)[0]
    assert (t.input, t.output, t.retrieved_context) == (None, None, ())
    assert t.input_tokens == 5


def test_a_string_only_redactor_also_scrubs_each_passage(db):
    import re

    email = re.compile(r"\S+@\S+")
    tracer = Tracer(db, redact=lambda s: email.sub("[email]", s))
    tracer.trace(lambda q: {"output": "mail a@b.co", "retrieved_context": ["ask c@d.co"]})("hi")
    t = load_traces(db)[0]
    assert (t.output, t.retrieved_context) == ("mail [email]", ("ask [email]",))


def test_sample_rate(db, monkeypatch):
    with pytest.raises(ValueError):
        Tracer(db, sample_rate=1.5)
    tracer = Tracer(db, sample_rate=0.5)
    rolls = iter([0.1, 0.9, 0.4, 0.6])
    monkeypatch.setattr("evalwatch.monitor.random.random", lambda: next(rolls))
    fn = tracer.trace(lambda q: q)
    assert [fn(i) for i in range(4)] == [0, 1, 2, 3]
    assert [t.input for t in load_traces(db)] == [0, 2]


def test_concurrent_writes(db):
    fn = Tracer(db).trace(lambda q: q)
    threads = [threading.Thread(target=fn, args=(f"q{i}",)) for i in range(30)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(load_traces(db)) == 30


def test_filters_since_name_and_limit(db):
    tracer = Tracer(db)
    now = datetime.now(UTC)
    for i, (name, age) in enumerate([("a", 48), ("a", 1), ("b", 1)]):
        started = (now - timedelta(hours=age)).isoformat(timespec="milliseconds")
        tracer.write(Trace(id=f"t{i}", name=name, started_at=started, latency_ms=1.0))
    assert len(load_traces(db, since=now - timedelta(hours=24))) == 2
    assert [t.id for t in load_traces(db, name="a")] == ["t0", "t1"]
    assert [t.id for t in load_traces(db, limit=1)] == ["t2"]
    with pytest.raises(FileNotFoundError):
        load_traces(db.with_name("missing.sqlite"))


def test_parse_since():
    now = datetime(2026, 12, 15, 12, tzinfo=UTC)
    assert parse_since("24h", now=now) == datetime(2026, 12, 14, 12, tzinfo=UTC)
    assert parse_since("7d", now=now) == datetime(2026, 12, 8, 12, tzinfo=UTC)
    assert parse_since("30m", now=now) == datetime(2026, 12, 15, 11, 30, tzinfo=UTC)
    assert parse_since("2026-12-01") == datetime(2026, 12, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="24h"):
        parse_since("yesterday")


def test_summary_per_function(db):
    tracer = Tracer(db, clock=ticking_clock(0.1))
    ok = tracer.trace(name="ok")(lambda q: {"output": "x", "model": "m"})
    for _ in range(3):
        ok("q")

    def boom(q):
        raise RuntimeError("x")

    bad = tracer.trace(name="bad")(boom)
    with pytest.raises(RuntimeError):
        bad("q")
    rows = {r["name"]: r for r in summarize(load_traces(db))}
    assert (rows["ok"]["calls"], rows["ok"]["errors"]) == (3, 0)
    assert rows["ok"]["latency_p95_ms"] == pytest.approx(100.0)
    assert (rows["bad"]["errors"], rows["bad"]["latency_p50_ms"]) == (1, None)


def test_traces_become_a_run_and_a_dataset_that_score(db):
    tracer = Tracer(db)
    fn = tracer.trace(lambda q: {"output": f"Within {q} days", "retrieved_ids": ["p1"]})
    fn("30")
    fn("")  # empty input: kept in the run, left out of the dataset
    traces = load_traces(db)
    run = traces_to_run(traces)
    dataset = traces_to_dataset(traces)
    assert len(run) == 2 and len(dataset) == 1
    assert run.results[0].retrieved_ids == ("p1",)
    report = score(run, dataset, [Regex(r"\d+ days")])
    assert report.cases[0].scores[0].passed is True


def test_cli_summary_and_export(db, tmp_path, capsys: pytest.CaptureFixture[str]):
    tracer = Tracer(db, clock=ticking_clock(0.05))
    fn = tracer.trace(name="support.answer")(lambda q: {"output": "ok", "model": "m"})
    for i in range(5):
        fn(f"question {i}")

    assert main(["traces", "summary", "--db", str(db), "--since", "1h"]) == 0
    out = capsys.readouterr().out
    assert "support.answer: 5 calls, 0 errors, latency p50 50 ms, p95 50 ms" in out

    run_file, ds_file = tmp_path / "live.json", tmp_path / "live.jsonl"
    args = ["traces", "export", "--db", str(db), "--run", str(run_file)]
    assert main([*args, "--dataset", str(ds_file), "--sample", "3"]) == 0
    assert main([*args, "--sample", "-1"]) == 2
    assert len(load_run(run_file)) == 3
    lines = [json.loads(line) for line in ds_file.read_text().splitlines()]
    assert len(lines) == 3 and lines[0]["tags"] == ["support.answer"]
    assert len(load_dataset(ds_file)) == 3  # valid test-set format

    assert main(["traces", "summary", "--db", str(db), "--name", "other"]) == 1
    assert main(["traces", "summary", "--db", str(tmp_path / "none.sqlite")]) == 2
    assert main(["traces", "summary", "--db", str(db), "--since", "soon"]) == 2
