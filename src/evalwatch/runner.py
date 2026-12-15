"""Run a test set against a target and record what happened, case by case.

Each case records the output, wall-clock latency, token counts, cost, and any error. A
failing case never stops the run: its error is recorded and the next case continues.
"""

from __future__ import annotations

import json
import math
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evalwatch.dataset import Dataset, TestCase
from evalwatch.pricing import PricingTable
from evalwatch.target import Target

__all__ = ["CaseResult", "RunResult", "RunSummary", "format_ms", "load_run", "run"]

RUN_FORMAT_VERSION = 1


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    output: Any = None
    latency_ms: float = 0.0
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    retrieved_ids: tuple[str, ...] = ()
    retrieved_context: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass(frozen=True)
class RunSummary:
    cases: int
    errors: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    unpriced_cases: int

    def format(self) -> str:
        cost = "n/a" if self.cost_usd is None else f"${self.cost_usd:.4f}"
        if self.unpriced_cases and self.cost_usd is not None:
            cost += f" ({self.unpriced_cases} cases unpriced)"
        p50 = "n/a" if self.latency_p50_ms is None else format_ms(self.latency_p50_ms)
        p95 = "n/a" if self.latency_p95_ms is None else format_ms(self.latency_p95_ms)
        return (
            f"cases {self.cases}, errors {self.errors}\n"
            f"latency p50 {p50}, p95 {p95}\n"
            f"tokens in {self.input_tokens}, out {self.output_tokens}\n"
            f"cost {cost}"
        )


@dataclass(frozen=True)
class RunResult:
    dataset: str
    started_at: str
    results: tuple[CaseResult, ...]
    duration_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, case_id: str) -> CaseResult:
        for r in self.results:
            if r.case_id == case_id:
                return r
        raise KeyError(case_id)

    def summary(self) -> RunSummary:
        ok = [r for r in self.results if r.ok]
        latencies = sorted(r.latency_ms for r in ok)
        priced = [r.cost_usd for r in ok if r.cost_usd is not None]
        return RunSummary(
            cases=len(self.results),
            errors=len(self.results) - len(ok),
            latency_p50_ms=_percentile(latencies, 50),
            latency_p95_ms=_percentile(latencies, 95),
            input_tokens=sum(r.input_tokens or 0 for r in ok),
            output_tokens=sum(r.output_tokens or 0 for r in ok),
            cost_usd=sum(priced) if priced else None,
            unpriced_cases=len(ok) - len(priced),
        )

    def save(self, path: str | Path) -> Path:
        """Write the run as JSON so it can be scored, compared, or reported later."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"format_version": RUN_FORMAT_VERSION, **asdict(self)}
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n")
        return path


def run(
    dataset: Dataset | Sequence[TestCase],
    target: Target,
    *,
    pricing: PricingTable | None = None,
    concurrency: int = 4,
    metadata: dict[str, Any] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> RunResult:
    """Call ``target`` once per case. Results keep the dataset's order."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    cases = list(dataset)
    pricing = pricing or PricingTable()
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    start = clock()

    def one(case: TestCase) -> CaseResult:
        t0 = clock()
        try:
            response = target(case.input)
        except Exception as exc:
            return CaseResult(
                case_id=case.id,
                latency_ms=(clock() - t0) * 1000,
                error=_describe(exc),
            )
        latency_ms = (clock() - t0) * 1000
        return CaseResult(
            case_id=case.id,
            output=response.output,
            latency_ms=latency_ms,
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=pricing.cost(response.model, response.input_tokens, response.output_tokens),
            retrieved_ids=response.retrieved_ids,
            retrieved_context=response.retrieved_context,
            metadata=response.metadata,
        )

    if concurrency == 1:
        results = [one(c) for c in cases]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(one, cases))

    name = dataset.name if isinstance(dataset, Dataset) else "unnamed"
    return RunResult(
        dataset=name,
        started_at=started_at,
        results=tuple(results),
        duration_s=clock() - start,
        metadata=dict(metadata or {}),
    )


def load_run(path: str | Path) -> RunResult:
    """Read a run written by :meth:`RunResult.save`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    version = data.pop("format_version", None)
    if version != RUN_FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported run format version {version!r}")
    results = tuple(
        CaseResult(
            **{
                **r,
                "retrieved_ids": tuple(r.get("retrieved_ids", ())),
                "retrieved_context": tuple(r.get("retrieved_context", ())),
            }
        )
        for r in data.pop("results")
    )
    return RunResult(results=results, **data)


def format_ms(ms: float) -> str:
    """Milliseconds for people: ``"840 ms"``, ``"4.2 ms"``, ``"0.06 ms"``, ``"2.1 s"``."""
    if ms >= 10_000:
        return f"{ms / 1000:.1f} s"
    if ms >= 10:
        return f"{ms:.0f} ms"
    if ms >= 1:
        return f"{ms:.1f} ms"
    return f"{ms:.2f} ms"


def _percentile(sorted_values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile; ``None`` for an empty list."""
    if not sorted_values:
        return None
    rank = max(1, math.ceil(pct / 100 * len(sorted_values)))
    return sorted_values[rank - 1]


def _describe(exc: BaseException) -> str:
    msg = str(exc).strip()
    name = type(exc).__name__
    if not msg:
        frame = traceback.extract_tb(exc.__traceback__)[-1:] if exc.__traceback__ else []
        where = f" at {frame[0].filename}:{frame[0].lineno}" if frame else ""
        return f"{name}{where}"
    return f"{name}: {msg}"
