"""Deterministic scorers: checks that need no model call, so they are free, fast and repeatable.

A scorer looks at one test case and what the target produced for it, and returns a
:class:`Score` between 0 and 1. A case the scorer cannot judge (no ``expected`` answer, no
``relevant_ids``) is *skipped* rather than counted as a pass or a fail. A case whose target
call raised an error fails every scorer.

=================  ===========================================================================
``ExactMatch``     output equals ``expected`` (any of them, if it is a list); a mapping
                   ``expected`` is compared as JSON, for tool calls and structured output
``Contains``       output contains ``expected`` (every string of a list, or any with
                   ``mode="any"``); partial credit for the fraction found
``Regex``          output matches a pattern
``JsonValid``      output is valid JSON, and matches a JSON Schema if one is given
``RecallAtK``      share of ``relevant_ids`` found in the first k ``retrieved_ids``
``ReciprocalRank`` 1 / rank of the first relevant document; its mean over a run is MRR
=================  ===========================================================================

Score a saved run with :func:`score`::

    report = score(load_run("runs/baseline.json"), load_dataset("golden.yaml"),
                   [Contains(), RecallAtK(5), ReciprocalRank()])
    print(report.format())
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

from evalwatch.dataset import Dataset, TestCase
from evalwatch.runner import CaseResult, RunResult

__all__ = [
    "CaseScores",
    "Contains",
    "ExactMatch",
    "JsonValid",
    "RecallAtK",
    "ReciprocalRank",
    "Regex",
    "Score",
    "ScoreReport",
    "Scorer",
    "ScorerSummary",
    "load_scores",
    "parse_scorer",
    "score",
]

SCORES_FORMAT_VERSION = 1


@dataclass(frozen=True)
class Score:
    """One scorer's verdict on one case. ``value`` is ``None`` when the case was skipped."""

    scorer: str
    value: float | None
    passed: bool | None
    reason: str = ""
    details: dict[str, Any] | None = None  # scorer-specific, e.g. per-claim verdicts

    @property
    def skipped(self) -> bool:
        return self.value is None


class Scorer(Protocol):
    name: str

    def __call__(self, case: TestCase, result: CaseResult) -> Score: ...


class _Base:
    """Shared plumbing: error handling, skipping, and the pass threshold."""

    name = "scorer"

    def __init__(self, *, threshold: float = 1.0) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.threshold = threshold

    def __call__(self, case: TestCase, result: CaseResult) -> Score:
        if not result.ok:
            return Score(self.name, 0.0, False, f"case errored: {result.error}")
        value, reason, *rest = self._score(case, result)
        details = rest[0] if rest else None
        if value is None:
            return Score(self.name, None, None, reason, details)
        return Score(self.name, value, value >= self.threshold, reason, details)

    def _score(self, case: TestCase, result: CaseResult) -> tuple[Any, ...]:
        """Return ``(value, reason)`` or ``(value, reason, details)``; value ``None`` skips."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"


# --- text and structure ---------------------------------------------------------------------


class ExactMatch(_Base):
    """Output equals the expected answer.

    With ``normalize=True`` (the default) case and runs of whitespace are ignored, so
    ``"30 Days"`` matches ``"30 days\\n"``. A list ``expected`` passes if any entry matches.
    A mapping ``expected`` is compared with the output parsed as JSON, key for key.
    """

    name = "exact"

    def __init__(self, *, normalize: bool = True, threshold: float = 1.0) -> None:
        super().__init__(threshold=threshold)
        self.normalize = normalize

    def _score(self, case: TestCase, result: CaseResult) -> tuple[float | None, str]:
        expected = case.expected
        if expected is None:
            return None, "no expected answer"
        if isinstance(expected, Mapping):
            got, error = _as_json(result.output)
            if error:
                return 0.0, error
            if got == expected:
                return 1.0, "matches"
            return 0.0, _describe_json_diff(expected, got)

        options = [expected] if isinstance(expected, str) else list(expected)
        text = self._norm(_as_text(result.output))
        if any(text == self._norm(o) for o in options):
            return 1.0, "matches"
        return 0.0, f"got {_short(_as_text(result.output))}"

    def _norm(self, text: str) -> str:
        return " ".join(text.split()).casefold() if self.normalize else text


class Contains(_Base):
    """Output contains each expected string.

    The strings are ``needles`` if given, otherwise the case's ``expected`` (a string or a
    list of strings). With ``mode="all"`` the value is the fraction found and the case passes
    when all are found; with ``mode="any"`` one is enough.
    """

    def __init__(
        self,
        needles: str | Sequence[str] | None = None,
        *,
        mode: str = "all",
        case_sensitive: bool = False,
        threshold: float = 1.0,
    ) -> None:
        super().__init__(threshold=threshold)
        if mode not in ("all", "any"):
            raise ValueError("mode must be 'all' or 'any'")
        self.needles = [needles] if isinstance(needles, str) else needles
        self.mode = mode
        self.case_sensitive = case_sensitive
        self.name = "contains" if mode == "all" else "contains-any"

    def _score(self, case: TestCase, result: CaseResult) -> tuple[float | None, str]:
        needles = self.needles
        if needles is None:
            if case.expected is None:
                return None, "no expected answer"
            if isinstance(case.expected, Mapping):
                return None, "expected is a mapping; use exact or json"
            needles = [case.expected] if isinstance(case.expected, str) else case.expected
        if not needles:
            return None, "nothing to look for"

        text = self._fold(_as_text(result.output))
        missing = [n for n in needles if self._fold(n) not in text]
        found = len(needles) - len(missing)
        if self.mode == "any":
            return (1.0, "found") if found else (0.0, f"none found of {len(needles)}")
        if not missing:
            return 1.0, f"found {found}/{len(needles)}"
        names = ", ".join(_short(m) for m in missing)
        return found / len(needles), f"found {found}/{len(needles)}; missing {names}"

    def _fold(self, text: str) -> str:
        return text if self.case_sensitive else text.casefold()


class Regex(_Base):
    """Output matches ``pattern`` somewhere (``re.search``), or as a whole with ``full=True``."""

    def __init__(
        self,
        pattern: str | re.Pattern[str],
        *,
        full: bool = False,
        name: str | None = None,
        threshold: float = 1.0,
    ) -> None:
        super().__init__(threshold=threshold)
        try:
            self.pattern = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"invalid regex {pattern!r}: {exc}") from None
        self.full = full
        self.name = name or f"regex:{self.pattern.pattern}"

    def _score(self, case: TestCase, result: CaseResult) -> tuple[float | None, str]:
        text = _as_text(result.output)
        match = self.pattern.fullmatch(text) if self.full else self.pattern.search(text)
        if match:
            return 1.0, f"matched {_short(match.group(0))}"
        return 0.0, f"no match in {_short(text)}"


class JsonValid(_Base):
    """Output is valid JSON and, if ``schema`` is given, valid against that JSON Schema.

    Output that is already a dict or list counts as JSON. Schema checks need the
    ``jsonschema`` package: ``pip install 'evalwatch-ci[jsonschema]'``.
    """

    def __init__(
        self,
        schema: Mapping[str, Any] | None = None,
        *,
        name: str | None = None,
        threshold: float = 1.0,
    ) -> None:
        super().__init__(threshold=threshold)
        self.schema = dict(schema) if schema is not None else None
        self._validator: Any = None
        if self.schema is not None:
            try:
                from jsonschema.validators import validator_for
            except ImportError:
                raise ImportError(
                    "JSON Schema checks need the jsonschema package: "
                    "pip install 'evalwatch-ci[jsonschema]'"
                ) from None
            cls = validator_for(self.schema)
            cls.check_schema(self.schema)
            self._validator = cls(self.schema)
        self.name = name or ("json" if schema is None else "json-schema")

    def _score(self, case: TestCase, result: CaseResult) -> tuple[float | None, str]:
        value, error = _as_json(result.output)
        if error:
            return 0.0, error
        if self._validator is None:
            return 1.0, "valid JSON"
        errors = sorted(self._validator.iter_errors(value), key=lambda e: list(e.path))
        if not errors:
            return 1.0, "matches schema"
        first = errors[0]
        where = "/".join(str(p) for p in first.path) or "(root)"
        more = f" (+{len(errors) - 1} more)" if len(errors) > 1 else ""
        return 0.0, f"{where}: {first.message}{more}"


# --- retrieval ------------------------------------------------------------------------------


class RecallAtK(_Base):
    """Share of the case's ``relevant_ids`` found in the first ``k`` ``retrieved_ids``."""

    def __init__(self, k: int, *, threshold: float = 1.0) -> None:
        super().__init__(threshold=threshold)
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k
        self.name = f"recall@{k}"

    def _score(self, case: TestCase, result: CaseResult) -> tuple[float | None, str]:
        relevant = set(case.relevant_ids)
        if not relevant:
            return None, "no relevant_ids"
        top = _dedupe(result.retrieved_ids)[: self.k]
        found = relevant.intersection(top)
        reason = f"found {len(found)}/{len(relevant)} in top {self.k}"
        if not result.retrieved_ids:
            reason += "; target returned no retrieved_ids"
        elif missing := sorted(relevant - found):
            reason += f"; missing {', '.join(missing)}"
        return len(found) / len(relevant), reason


class ReciprocalRank(_Base):
    """1 / rank of the first relevant document in ``retrieved_ids`` (0 if none).

    The mean over a run is the mean reciprocal rank (MRR). With ``k``, only the first ``k``
    results count. A case passes when its first result is relevant, unless you lower
    ``threshold`` (0.5 also accepts rank 2).
    """

    def __init__(self, k: int | None = None, *, threshold: float = 1.0) -> None:
        super().__init__(threshold=threshold)
        if k is not None and k < 1:
            raise ValueError("k must be at least 1")
        self.k = k
        self.name = "mrr" if k is None else f"mrr@{k}"

    def _score(self, case: TestCase, result: CaseResult) -> tuple[float | None, str]:
        relevant = set(case.relevant_ids)
        if not relevant:
            return None, "no relevant_ids"
        ranked = _dedupe(result.retrieved_ids)
        if self.k is not None:
            ranked = ranked[: self.k]
        for rank, doc in enumerate(ranked, start=1):
            if doc in relevant:
                return 1.0 / rank, f"first relevant at rank {rank} ({doc})"
        if not result.retrieved_ids:
            return 0.0, "target returned no retrieved_ids"
        return 0.0, f"no relevant document in {len(ranked)} results"


# --- scoring a run --------------------------------------------------------------------------


@dataclass(frozen=True)
class CaseScores:
    case_id: str
    scores: tuple[Score, ...]

    def __getitem__(self, scorer: str) -> Score:
        for s in self.scores:
            if s.scorer == scorer:
                return s
        raise KeyError(scorer)


@dataclass(frozen=True)
class ScorerSummary:
    scorer: str
    scored: int
    skipped: int
    passed: int
    mean: float | None

    @property
    def pass_rate(self) -> float | None:
        return self.passed / self.scored if self.scored else None


@dataclass(frozen=True)
class ScoreReport:
    """Every scorer's verdict on every case of a run."""

    dataset: str
    run_started_at: str
    scorers: tuple[str, ...]
    cases: tuple[CaseScores, ...]
    unmatched: tuple[str, ...] = ()  # case ids in the run that the dataset does not have
    metadata: dict[str, Any] = field(default_factory=dict)  # e.g. judge usage and cost

    def __getitem__(self, case_id: str) -> CaseScores:
        for c in self.cases:
            if c.case_id == case_id:
                return c
        raise KeyError(case_id)

    def summary(self) -> tuple[ScorerSummary, ...]:
        out = []
        for name in self.scorers:
            scores = [c[name] for c in self.cases]
            values = [s.value for s in scores if s.value is not None]
            out.append(
                ScorerSummary(
                    scorer=name,
                    scored=len(values),
                    skipped=len(scores) - len(values),
                    passed=sum(1 for s in scores if s.passed),
                    mean=sum(values) / len(values) if values else None,
                )
            )
        return tuple(out)

    def failures(self) -> list[tuple[str, Score]]:
        """``(case_id, score)`` for every score that did not pass, in case order."""
        return [(c.case_id, s) for c in self.cases for s in c.scores if s.passed is False]

    def format(self) -> str:
        rows = [("scorer", "scored", "skipped", "pass rate", "mean")]
        for s in self.summary():
            rate = "n/a" if s.pass_rate is None else f"{s.pass_rate:.0%}"
            mean = "n/a" if s.mean is None else f"{s.mean:.2f}"
            rows.append((s.scorer, str(s.scored), str(s.skipped), rate, mean))
        width = max(len(r[0]) for r in rows)
        lines = [
            f"{r[0]:<{width}}  {r[1]:>6}  {r[2]:>7}  {r[3]:>9}  {r[4]:>5}".rstrip() for r in rows
        ]
        return "\n".join(lines)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "format_version": SCORES_FORMAT_VERSION,
            **asdict(self),
            "summary": [{**asdict(s), "pass_rate": s.pass_rate} for s in self.summary()],
        }
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n")
        return path


def score(
    run: RunResult,
    dataset: Dataset | Sequence[TestCase],
    scorers: Sequence[Scorer],
    *,
    concurrency: int = 1,
    metadata: dict[str, Any] | None = None,
) -> ScoreReport:
    """Apply every scorer to every case of ``run``, matching cases to the dataset by id.

    Dataset cases missing from the run (for example, a run filtered by tag) are left out.
    Run cases missing from the dataset are listed in ``unmatched`` and not scored.
    ``concurrency`` scores that many cases at once, which matters for LLM judges.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if not scorers:
        raise ValueError("give at least one scorer")
    names = [s.name for s in scorers]
    if dupes := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"scorer names must be unique; repeated: {', '.join(dupes)}")

    by_id = {c.id: c for c in dataset}
    pairs, unmatched = [], []
    for result in run:
        case = by_id.get(result.case_id)
        if case is None:
            unmatched.append(result.case_id)
        else:
            pairs.append((case, result))

    def one(pair: tuple[TestCase, CaseResult]) -> CaseScores:
        case, result = pair
        return CaseScores(case.id, tuple(s(case, result) for s in scorers))

    if concurrency == 1:
        cases = [one(p) for p in pairs]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            cases = list(pool.map(one, pairs))
    return ScoreReport(
        dataset=run.dataset,
        run_started_at=run.started_at,
        scorers=tuple(names),
        cases=tuple(cases),
        unmatched=tuple(unmatched),
        metadata=dict(metadata or {}),
    )


def load_scores(path: str | Path) -> ScoreReport:
    """Read a report written by :meth:`ScoreReport.save`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    version = data.get("format_version")
    if version != SCORES_FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported scores format version {version!r}")
    cases = tuple(
        CaseScores(c["case_id"], tuple(Score(**s) for s in c["scores"])) for c in data["cases"]
    )
    return ScoreReport(
        dataset=data["dataset"],
        run_started_at=data["run_started_at"],
        scorers=tuple(data["scorers"]),
        cases=cases,
        unmatched=tuple(data.get("unmatched", ())),
        metadata=dict(data.get("metadata") or {}),
    )


_SPEC_HELP = (
    "exact, contains, contains-any, regex:PATTERN, json, json-schema:FILE, recall@K, mrr, "
    "mrr@K, lexical-groundedness"
)


def parse_scorer(spec: str) -> Scorer:
    """Build a scorer from a short spec, as used on the command line.

    ``exact``, ``contains``, ``contains-any``, ``regex:PATTERN``, ``json``,
    ``json-schema:FILE`` (JSON or YAML), ``recall@K``, ``mrr``, ``mrr@K``.
    """
    head, sep, arg = spec.partition(":")
    if sep and head == "regex":
        return Regex(arg)
    if sep and head == "json-schema":
        return JsonValid(_load_schema(arg), name=f"json-schema:{Path(arg).name}")
    if spec in ("lexical-groundedness", "lexical-groundedness:reference"):
        from evalwatch.groundedness import LexicalGroundedness

        return LexicalGroundedness(
            source="reference" if spec.endswith(":reference") else "retrieved"
        )
    simple: dict[str, Any] = {
        "exact": ExactMatch,
        "contains": Contains,
        "contains-any": lambda: Contains(mode="any"),
        "json": JsonValid,
        "mrr": ReciprocalRank,
    }
    if spec in simple:
        return simple[spec]()  # type: ignore[no-any-return]
    if m := re.fullmatch(r"(recall|mrr)@(\d+)", spec):
        k = int(m.group(2))
        return RecallAtK(k) if m.group(1) == "recall" else ReciprocalRank(k)
    raise ValueError(f"unknown scorer {spec!r}; use one of: {_SPEC_HELP}")


# --- helpers --------------------------------------------------------------------------------


def _load_schema(path: str) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    try:
        data = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: could not parse schema") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: a JSON Schema must be a mapping")
    return dict(data)


def tag_safe(text: str) -> str:
    """Escape ``<`` and ``>`` so untrusted text can't close the tag it is wrapped in."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _as_text(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    return json.dumps(output, ensure_ascii=False, sort_keys=True)


def _as_json(output: Any) -> tuple[Any, str | None]:
    """Parse output as JSON. Returns ``(value, None)`` or ``(None, reason)``."""
    if isinstance(output, Mapping | list):
        return output, None
    if not isinstance(output, str):
        return None, f"output is {type(output).__name__}, not JSON"
    try:
        return json.loads(output), None
    except json.JSONDecodeError as exc:
        return None, f"not valid JSON ({exc.msg} at line {exc.lineno} column {exc.colno})"


def _describe_json_diff(expected: Mapping[str, Any], got: Any) -> str:
    if not isinstance(got, Mapping):
        return f"expected an object, got {type(got).__name__}"
    keys = sorted(set(expected) | set(got))
    diffs = [k for k in keys if expected.get(k, _MISSING) != got.get(k, _MISSING)]
    parts = []
    for k in diffs[:3]:
        want = _short(json.dumps(expected[k])) if k in expected else "(absent)"
        have = _short(json.dumps(got[k])) if k in got else "(absent)"
        parts.append(f"{k}: expected {want}, got {have}")
    more = f" (+{len(diffs) - 3} more)" if len(diffs) > 3 else ""
    return "; ".join(parts) + more


_MISSING = object()


def _dedupe(ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(ids))


def _short(text: str, limit: int = 60) -> str:
    text = " ".join(text.split())
    return repr(text if len(text) <= limit else text[: limit - 1] + "…")
