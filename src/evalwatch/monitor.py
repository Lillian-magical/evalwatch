"""Production monitoring: record real calls, then evaluate them like a test run.

Decorate the function your app already calls::

    from evalwatch import Tracer

    tracer = Tracer(".evalwatch/traces.sqlite", pricing=load_pricing("prices.yaml"))

    @tracer.trace
    def answer(question: str) -> dict:      # same return shapes as an evalwatch target
        ...

Every call is stored in a local SQLite file: input, output, latency, model, tokens, cost,
retrieved documents, and any exception (which is re-raised unchanged). ``async def``
functions work too. Nothing leaves the machine.

Recording never breaks the app: if writing a trace fails, the call still returns
normally and the problem is logged once through the ``evalwatch`` logger.

Privacy: ``redact`` transforms the input, the output and each retrieved passage before
they are stored (it receives whatever the function took and returned; for a text app,
strings), and
``capture_content=False`` stores only timings, tokens, cost and errors. ``sample_rate``
records a share of calls.

Then, from the shell::

    evalwatch traces summary --since 24h
    evalwatch traces export --since 24h --run runs/live.json --dataset runs/live.jsonl
    evalwatch score runs/live.json runs/live.jsonl -s groundedness --judge-model ...

The export turns traffic into a run and a test set, so every scorer, report and gate
works on real usage. Edit the exported test set (add ``expected`` answers) to promote real
questions into your golden set.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
import math
import random
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar

from evalwatch.dataset import Dataset, TestCase
from evalwatch.pricing import PricingTable
from evalwatch.runner import CaseResult, RunResult
from evalwatch.target import Response, to_response

__all__ = [
    "Trace",
    "Tracer",
    "load_traces",
    "parse_since",
    "summarize",
    "traces_to_dataset",
    "traces_to_run",
]

log = logging.getLogger("evalwatch")
F = TypeVar("F", bound=Callable[..., Any])

_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    started_at TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    input TEXT,
    output TEXT,
    model TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd REAL,
    retrieved_ids TEXT,
    retrieved_context TEXT,
    metadata TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS traces_started_at ON traces (started_at);
"""


@dataclass(frozen=True)
class Trace:
    id: str
    name: str
    started_at: str
    latency_ms: float
    input: Any = None
    output: Any = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    retrieved_ids: tuple[str, ...] = ()
    retrieved_context: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class Tracer:
    """Records calls to decorated functions in a SQLite file."""

    def __init__(
        self,
        path: str | Path = ".evalwatch/traces.sqlite",
        *,
        pricing: PricingTable | None = None,
        redact: Callable[[Any], Any] | None = None,
        capture_content: bool = True,
        sample_rate: float = 1.0,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not 0.0 <= sample_rate <= 1.0:
            raise ValueError("sample_rate must be between 0 and 1")
        self.path = Path(path)
        self.pricing = pricing or PricingTable()
        self.redact = redact
        self.capture_content = capture_content
        self.sample_rate = sample_rate
        self.clock = clock
        self._lock = threading.Lock()
        self._ready = False
        self._warned = False

    # --- decorating -----------------------------------------------------------------------

    def trace(self, fn: F | None = None, *, name: str | None = None) -> Any:
        """Decorator: ``@tracer.trace`` or ``@tracer.trace(name="rag.answer")``.

        The first positional argument is recorded as the input (or all arguments, if the
        function takes more than one). The return value is read like a target's: a string,
        a :class:`~evalwatch.Response`, or a mapping with ``output`` and optional usage and
        retrieval fields. The function's own return value is passed back untouched.
        """
        if fn is None:
            return lambda f: self.trace(f, name=name)
        label = name or f"{fn.__module__}.{fn.__qualname__}"

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                if not self._sampled():
                    return await fn(*args, **kwargs)
                started, t0 = _now(), self.clock()
                try:
                    value = await fn(*args, **kwargs)
                except Exception as exc:
                    self._record(label, started, t0, args, kwargs, error=exc)
                    raise
                self._record(label, started, t0, args, kwargs, value=value)
                return value

            return async_wrapper

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not self._sampled():
                return fn(*args, **kwargs)
            started, t0 = _now(), self.clock()
            try:
                value = fn(*args, **kwargs)
            except Exception as exc:
                self._record(label, started, t0, args, kwargs, error=exc)
                raise
            self._record(label, started, t0, args, kwargs, value=value)
            return value

        return wrapper

    def _sampled(self) -> bool:
        return self.sample_rate >= 1.0 or random.random() < self.sample_rate

    # --- writing --------------------------------------------------------------------------

    def _record(
        self,
        name: str,
        started_at: str,
        t0: float,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        value: Any = None,
        error: BaseException | None = None,
    ) -> None:
        latency_ms = (self.clock() - t0) * 1000
        try:
            response: Response | None = None
            if error is None:
                try:
                    response = to_response(value)
                except Exception:
                    response = Response(output=_jsonable(value))
            self.write(
                Trace(
                    id=uuid.uuid4().hex,
                    name=name,
                    started_at=started_at,
                    latency_ms=latency_ms,
                    input=self._content(_input_of(args, kwargs)),
                    output=self._content(response.output) if response else None,
                    model=response.model if response else None,
                    input_tokens=response.input_tokens if response else None,
                    output_tokens=response.output_tokens if response else None,
                    cost_usd=(
                        self.pricing.cost(
                            response.model, response.input_tokens, response.output_tokens
                        )
                        if response
                        else None
                    ),
                    retrieved_ids=response.retrieved_ids if response else (),
                    retrieved_context=(
                        tuple(self._content(p) for p in response.retrieved_context)
                        if response and self.capture_content
                        else ()
                    ),
                    metadata=dict(response.metadata) if response else {},
                    error=None if error is None else f"{type(error).__name__}: {error}",
                )
            )
        except Exception:  # never let monitoring break the app
            if not self._warned:
                self._warned = True
                log.exception("evalwatch: could not record a trace in %s", self.path)

    def _content(self, value: Any) -> Any:
        if not self.capture_content:
            return None
        return self.redact(value) if self.redact else value

    def write(self, trace: Trace) -> None:
        """Store one trace. Public so traces from other sources can be imported."""
        row = (
            trace.id,
            trace.name,
            trace.started_at,
            trace.latency_ms,
            _dump(trace.input),
            _dump(trace.output),
            trace.model,
            trace.input_tokens,
            trace.output_tokens,
            trace.cost_usd,
            json.dumps(list(trace.retrieved_ids)),
            json.dumps(list(trace.retrieved_context), ensure_ascii=False),
            json.dumps(trace.metadata, ensure_ascii=False, default=str),
            trace.error,
        )
        with self._lock:
            db = sqlite3.connect(self.path if self._ready else self._prepare(), timeout=30)
            try:
                with db:
                    db.execute(f"INSERT INTO traces VALUES ({', '.join('?' * len(row))})", row)
            finally:
                db.close()

    def _prepare(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)
        finally:
            db.close()
        self._ready = True
        return self.path


# --- reading --------------------------------------------------------------------------------


def load_traces(
    path: str | Path = ".evalwatch/traces.sqlite",
    *,
    since: datetime | None = None,
    name: str | None = None,
    limit: int | None = None,
) -> list[Trace]:
    """Read traces, oldest first, optionally only since a time or for one function."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no trace database at {path}")
    query, params = "SELECT * FROM traces WHERE 1=1", []
    if since is not None:
        query += " AND started_at >= ?"
        params.append(since.astimezone(UTC).isoformat(timespec="milliseconds"))
    if name is not None:
        query += " AND name = ?"
        params.append(name)
    query += " ORDER BY started_at"
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    try:
        rows = db.execute(query, params).fetchall()
    finally:
        db.close()
    traces = [_from_row(r) for r in rows]
    return traces[-limit:] if limit else traces


def parse_since(text: str, *, now: datetime | None = None) -> datetime:
    """``"24h"``, ``"7d"``, ``"30m"`` or an ISO date/time, to a UTC datetime."""
    now = now or datetime.now(UTC)
    units = {"m": "minutes", "h": "hours", "d": "days"}
    if text[:-1].isdigit() and text[-1:] in units:
        return now - timedelta(**{units[text[-1]]: int(text[:-1])})
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(
            f"--since must look like 24h, 7d, 30m or an ISO date, got {text!r}"
        ) from None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def traces_to_run(traces: list[Trace], *, name: str = "live") -> RunResult:
    """Turn traces into a run, so scorers, reports and gates work on real traffic."""
    results = tuple(
        CaseResult(
            case_id=_case_id(t),
            output=t.output,
            latency_ms=t.latency_ms,
            model=t.model,
            input_tokens=t.input_tokens,
            output_tokens=t.output_tokens,
            cost_usd=t.cost_usd,
            retrieved_ids=t.retrieved_ids,
            retrieved_context=t.retrieved_context,
            metadata={**t.metadata, "trace": t.name, "started_at": t.started_at},
            error=t.error,
        )
        for t in traces
    )
    started = traces[0].started_at if traces else _now()
    return RunResult(dataset=name, started_at=started, results=results)


def traces_to_dataset(traces: list[Trace], *, name: str = "live") -> Dataset:
    """Turn traces into test cases (inputs only), ready to label as a golden set."""
    cases = []
    for t in traces:
        if t.input is None or t.input == "":
            continue
        value = t.input if isinstance(t.input, str | dict) else json.dumps(t.input)
        cases.append(
            TestCase(
                id=_case_id(t),
                input=value,
                tags=(t.name,),
                metadata={"trace": t.name, "started_at": t.started_at},
            )
        )
    return Dataset(name=name, cases=tuple(cases))


def summarize(traces: list[Trace]) -> list[dict[str, Any]]:
    """Per-function totals: calls, errors, latency p50/p95, tokens, cost."""
    groups: dict[str, list[Trace]] = {}
    for t in traces:
        groups.setdefault(t.name, []).append(t)
    out = []
    for name in sorted(groups):
        ts = groups[name]
        lat = sorted(t.latency_ms for t in ts if t.error is None)
        costs = [t.cost_usd for t in ts if t.cost_usd is not None]
        out.append(
            {
                "name": name,
                "calls": len(ts),
                "errors": sum(t.error is not None for t in ts),
                "latency_p50_ms": _pct(lat, 50),
                "latency_p95_ms": _pct(lat, 95),
                "input_tokens": sum(t.input_tokens or 0 for t in ts),
                "output_tokens": sum(t.output_tokens or 0 for t in ts),
                "cost_usd": sum(costs) if costs else None,
                "first": ts[0].started_at,
                "last": ts[-1].started_at,
            }
        )
    return out


# --- helpers --------------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _input_of(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if len(args) == 1 and not kwargs:
        return _jsonable(args[0])
    if not args and len(kwargs) == 1:
        return _jsonable(next(iter(kwargs.values())))
    return _jsonable({"args": list(args), "kwargs": kwargs})


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return json.loads(json.dumps(value, default=str))


def _dump(value: Any) -> str | None:
    return None if value is None else json.dumps(value, ensure_ascii=False, default=str)


def _load(text: str | None) -> Any:
    return None if text is None else json.loads(text)


def _from_row(r: sqlite3.Row) -> Trace:
    return Trace(
        id=r["id"],
        name=r["name"],
        started_at=r["started_at"],
        latency_ms=r["latency_ms"],
        input=_load(r["input"]),
        output=_load(r["output"]),
        model=r["model"],
        input_tokens=r["input_tokens"],
        output_tokens=r["output_tokens"],
        cost_usd=r["cost_usd"],
        retrieved_ids=tuple(json.loads(r["retrieved_ids"] or "[]")),
        retrieved_context=tuple(json.loads(r["retrieved_context"] or "[]")),
        metadata=json.loads(r["metadata"] or "{}"),
        error=r["error"],
    )


def _case_id(t: Trace) -> str:
    return f"trace-{t.id[:12]}"


def _pct(sorted_values: list[float], pct: float) -> float | None:
    if not sorted_values:
        return None
    return sorted_values[max(1, math.ceil(pct / 100 * len(sorted_values))) - 1]
