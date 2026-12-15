"""Golden test sets: the format, a loader, and validation.

A test set is a list of cases. Each case says what goes into the system under test and,
optionally, what a good result looks like::

    id: refund-window            # required, unique within the set
    input: How long do I have to return an item?   # required: a string or a mapping
    expected: 30 days            # optional: reference answer (string, list of strings, or mapping)
    context:                     # optional: passages a correct answer must be grounded in
      - Items can be returned within 30 days of delivery.
    relevant_ids: [policy-12]    # optional: ids of documents retrieval should return
    tags: [policy, returns]      # optional: for filtering and per-tag reporting
    metadata: {owner: support}   # optional: anything else, carried through untouched

Files can be JSONL (one case per line), JSON (a list of cases), or YAML (a list of cases,
or a mapping with ``name``, ``description`` and ``cases``).
"""

from __future__ import annotations

import difflib
import json
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

__all__ = ["Dataset", "DatasetError", "TestCase", "load_dataset"]

Expected = str | list[str] | dict[str, Any]

_CASE_FIELDS = ("id", "input", "expected", "context", "relevant_ids", "tags", "metadata")
_FILE_FIELDS = ("name", "description", "cases")
_SUFFIXES = {".jsonl": "jsonl", ".json": "json", ".yaml": "yaml", ".yml": "yaml"}


@dataclass(frozen=True)
class TestCase:
    """One golden example."""

    __test__ = False  # stop pytest from collecting this class

    id: str
    input: str | dict[str, Any]
    expected: Expected | None = None
    context: tuple[str, ...] = ()
    relevant_ids: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Dataset:
    """A validated, ordered collection of test cases."""

    name: str
    cases: tuple[TestCase, ...]
    description: str = ""
    source: Path | None = None

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self) -> Iterator[TestCase]:
        return iter(self.cases)

    def __getitem__(self, case_id: str) -> TestCase:
        for case in self.cases:
            if case.id == case_id:
                return case
        raise KeyError(case_id)

    def tag_counts(self) -> Counter[str]:
        return Counter(tag for case in self.cases for tag in case.tags)

    def filter(self, *, tags: Iterable[str] = (), exclude_tags: Iterable[str] = ()) -> Dataset:
        """Keep cases that carry every tag in ``tags`` and none in ``exclude_tags``."""
        need, drop = set(tags), set(exclude_tags)
        kept = tuple(
            c for c in self.cases if need.issubset(c.tags) and not drop.intersection(c.tags)
        )
        return Dataset(self.name, kept, self.description, self.source)


class DatasetError(ValueError):
    """Raised when a test-set file is malformed. Lists every problem found, not just the first."""

    def __init__(self, source: str, problems: list[str]) -> None:
        self.source = source
        self.problems = problems
        lines = "\n".join(f"  - {p}" for p in problems)
        noun = "problem" if len(problems) == 1 else "problems"
        super().__init__(f"{source}: {len(problems)} {noun}\n{lines}")


def load_dataset(path: str | Path, *, name: str | None = None) -> Dataset:
    """Load and validate a test set from a ``.jsonl``, ``.json``, ``.yaml`` or ``.yml`` file."""
    path = Path(path)
    fmt = _SUFFIXES.get(path.suffix.lower())
    if fmt is None:
        supported = ", ".join(sorted(_SUFFIXES))
        raise DatasetError(str(path), [f"unsupported file type {path.suffix!r} (use {supported})"])
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise DatasetError(str(path), ["file not found"]) from None

    problems: list[str] = []
    meta: dict[str, Any] = {}
    if fmt == "jsonl":
        raw = list(_parse_jsonl(text, problems))
    else:
        raw, meta = _parse_document(text, fmt, problems)

    cases = _validate_cases(raw, problems)
    if problems:
        raise DatasetError(str(path), problems)
    return Dataset(
        name=name or str(meta.get("name") or path.stem),
        description=str(meta.get("description") or ""),
        cases=tuple(cases),
        source=path,
    )


# --- parsing ---------------------------------------------------------------------------------


def _parse_jsonl(text: str, problems: list[str]) -> Iterator[tuple[str, Any]]:
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            yield f"line {lineno}", json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"line {lineno}: invalid JSON ({exc.msg})")


def _parse_document(
    text: str, fmt: str, problems: list[str]
) -> tuple[list[tuple[str, Any]], dict[str, Any]]:
    try:
        doc = json.loads(text) if fmt == "json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        problems.append(f"could not parse {fmt.upper()}: {_first_line(exc)}")
        return [], {}

    meta: dict[str, Any] = {}
    if isinstance(doc, Mapping):
        unknown = [k for k in doc if k not in _FILE_FIELDS]
        problems.extend(_unknown_key(k, _FILE_FIELDS, "top level") for k in unknown)
        meta = {k: doc[k] for k in ("name", "description") if k in doc}
        doc = doc.get("cases")
        if doc is None:
            problems.append("top level: missing 'cases'")
            return [], meta
    if not isinstance(doc, list):
        problems.append("expected a list of cases, or a mapping with a 'cases' list")
        return [], meta
    return [(f"case {i}", item) for i, item in enumerate(doc, start=1)], meta


# --- validation ------------------------------------------------------------------------------


def _validate_cases(raw: list[tuple[str, Any]], problems: list[str]) -> list[TestCase]:
    cases: list[TestCase] = []
    seen: dict[str, str] = {}
    for where, item in raw:
        # Check ids on the raw item so a duplicate is reported even if either case has
        # other problems too.
        case_id = item.get("id") if isinstance(item, Mapping) else None
        if isinstance(case_id, str) and case_id.strip():
            if case_id in seen:
                problems.append(
                    f"{where}: duplicate id {case_id!r} (first used at {seen[case_id]})"
                )
                continue
            seen[case_id] = where
        case = _validate_case(where, item, problems)
        if case is None:
            continue
        cases.append(case)
    if not raw and not problems:
        problems.append("no test cases found")
    return cases


def _validate_case(where: str, item: Any, problems: list[str]) -> TestCase | None:
    if not isinstance(item, Mapping):
        problems.append(f"{where}: expected a mapping, got {type(item).__name__}")
        return None

    case_id = item.get("id")
    label = f"{where} (id={case_id!r})" if isinstance(case_id, str) and case_id else where
    before = len(problems)

    problems.extend(
        f"{label}: {_unknown_key(k, _CASE_FIELDS)}" for k in item if k not in _CASE_FIELDS
    )

    if not isinstance(case_id, str) or not case_id.strip():
        problems.append(f"{label}: 'id' is required and must be a non-empty string")

    if "input" not in item:
        problems.append(f"{label}: 'input' is required")
    elif not _is_nonempty_str(item["input"]) and not isinstance(item["input"], Mapping):
        problems.append(f"{label}: 'input' must be a non-empty string or a mapping")

    expected = item.get("expected")
    if expected is not None and not (
        isinstance(expected, str | Mapping) or _is_str_list(expected, allow_empty=False)
    ):
        problems.append(f"{label}: 'expected' must be a string, a list of strings, or a mapping")

    for key in ("context", "relevant_ids", "tags"):
        if key in item and not _is_str_list(item[key]):
            problems.append(f"{label}: '{key}' must be a list of strings")

    if "metadata" in item and not isinstance(item["metadata"], Mapping):
        problems.append(f"{label}: 'metadata' must be a mapping")

    if len(problems) > before:
        return None
    return TestCase(
        id=str(case_id),
        input=item["input"] if isinstance(item["input"], str) else dict(item["input"]),
        expected=dict(expected) if isinstance(expected, Mapping) else expected,
        context=tuple(item.get("context", ())),
        relevant_ids=tuple(item.get("relevant_ids", ())),
        tags=tuple(item.get("tags", ())),
        metadata=dict(item.get("metadata", {})),
    )


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_str_list(value: Any, *, allow_empty: bool = True) -> bool:
    return (
        isinstance(value, list)
        and (allow_empty or bool(value))
        and all(isinstance(v, str) for v in value)
    )


def _unknown_key(key: Any, allowed: tuple[str, ...], where: str = "") -> str:
    prefix = f"{where}: " if where else ""
    hint = difflib.get_close_matches(str(key), allowed, n=1)
    suggestion = f" (did you mean {hint[0]!r}?)" if hint else ""
    return f"{prefix}unknown field {key!r}{suggestion}"


def _first_line(exc: Exception) -> str:
    return str(exc).strip().splitlines()[0]
