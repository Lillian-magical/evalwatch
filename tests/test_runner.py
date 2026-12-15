from __future__ import annotations

import itertools
import threading
from pathlib import Path

import pytest

from evalwatch import (
    CallableTarget,
    Dataset,
    PricingTable,
    Response,
    TestCase,
    load_dataset,
    load_run,
    run,
)
from evalwatch.runner import _percentile

EXAMPLES = Path(__file__).parent.parent / "examples"


def dataset(*inputs: str) -> Dataset:
    return Dataset("d", tuple(TestCase(id=f"c{i}", input=q) for i, q in enumerate(inputs)))


def fake_clock(step: float = 0.1):  # type: ignore[no-untyped-def]
    """Each call advances 100 ms, so every case measures exactly 100 ms."""
    counter = itertools.count()
    return lambda: next(counter) * step


def test_records_output_tokens_cost_and_latency() -> None:
    def app(q: str) -> Response:
        return Response(output=q.upper(), model="m", input_tokens=1000, output_tokens=500)

    pricing = PricingTable({"m": {"input": 2.0, "output": 10.0}})
    result = run(
        dataset("a", "b"), CallableTarget(app), pricing=pricing, concurrency=1, clock=fake_clock()
    )
    assert [r.output for r in result] == ["A", "B"]
    first = result["c0"]
    assert first.latency_ms == pytest.approx(100)
    assert first.cost_usd == pytest.approx(0.007)
    summary = result.summary()
    assert summary.cases == 2
    assert summary.errors == 0
    assert summary.input_tokens == 2000
    assert summary.cost_usd == pytest.approx(0.014)
    assert summary.latency_p50_ms == pytest.approx(100)


def test_errors_are_recorded_and_do_not_stop_the_run() -> None:
    def app(q: str) -> str:
        if q == "bad":
            raise ValueError("model timed out")
        return "fine"

    result = run(dataset("ok", "bad", "ok2"), CallableTarget(app))
    assert [r.ok for r in result] == [True, False, True]
    assert result["c1"].error == "ValueError: model timed out"
    assert result.summary().errors == 1


def test_error_without_message_names_the_exception() -> None:
    def app(q: str) -> str:
        raise KeyError

    result = run(dataset("x"), CallableTarget(app))
    assert result["c0"].error.startswith("KeyError at ")


def test_concurrency_keeps_order_and_runs_in_parallel() -> None:
    active = 0
    peak = 0
    lock = threading.Lock()
    barrier = threading.Barrier(4, timeout=5)

    def app(q: str) -> str:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        barrier.wait()  # only passes if 4 calls are in flight together
        with lock:
            active -= 1
        return q

    inputs = [str(i) for i in range(8)]
    result = run(dataset(*inputs), CallableTarget(app), concurrency=4)
    assert [r.output for r in result] == inputs
    assert peak == 4


def test_unpriced_models_are_counted_not_guessed() -> None:
    def app(q: str) -> Response:
        return Response(output=q, model=q, input_tokens=10, output_tokens=10)

    pricing = PricingTable({"known": {"input": 1, "output": 1}})
    summary = run(dataset("known", "mystery"), CallableTarget(app), pricing=pricing).summary()
    assert summary.unpriced_cases == 1
    assert "1 cases unpriced" in summary.format()


def test_no_pricing_means_cost_na() -> None:
    summary = run(dataset("a"), CallableTarget(lambda q: q)).summary()
    assert summary.cost_usd is None
    assert "cost n/a" in summary.format()


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    def app(q: str) -> dict:
        return {"output": {"tool": q}, "retrieved_ids": ["d1"], "model": "m"}

    result = run(dataset("a", "b"), CallableTarget(app), metadata={"commit": "abc123"})
    path = result.save(tmp_path / "nested" / "run.json")
    loaded = load_run(path)
    assert loaded == result


def test_load_rejects_unknown_format(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    path.write_text('{"format_version": 99, "results": []}')
    with pytest.raises(ValueError, match="unsupported run format"):
        load_run(path)


def test_concurrency_must_be_positive() -> None:
    with pytest.raises(ValueError):
        run(dataset("a"), CallableTarget(lambda q: q), concurrency=0)


def test_example_app_on_example_dataset() -> None:
    from examples.support_bot import answer

    ds = load_dataset(EXAMPLES / "datasets" / "support_faq.yaml")
    result = run(ds, CallableTarget(answer))
    assert result.summary().errors == 0
    assert result["shipping-egypt"].retrieved_ids == ("policy-shipping",)


@pytest.mark.parametrize(
    ("values", "pct", "expected"),
    [([], 50, None), ([5.0], 95, 5.0), ([1, 2, 3, 4], 50, 2), ([*range(1, 101)], 95, 95)],
)
def test_percentile(values: list[float], pct: float, expected: float | None) -> None:
    assert _percentile(values, pct) == expected


def test_format_ms():
    from evalwatch.runner import format_ms

    assert [format_ms(v) for v in (0.0612, 4.21, 840.4, 23_400)] == [
        "0.06 ms",
        "4.2 ms",
        "840 ms",
        "23.4 s",
    ]
