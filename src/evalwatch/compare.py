"""Regression gate: did the candidate get worse than the baseline, beyond noise?

Comparing two averages is how eval gates cry wolf. A judge that scores the same answer 0.83
today and 0.78 tomorrow will block a release that changed nothing. evalwatch compares the
same cases one by one instead:

* every case that passed in the baseline and fails in the candidate is a **regression**,
  every case that went the other way is an **improvement**;
* an exact McNemar test on those flips says whether the difference is bigger than chance
  (``p``), using only the cases that changed, so case difficulty cancels out;
* the report says how small a drop the test set *can* detect, so "no significant change"
  on 20 cases is not mistaken for "no change".

Three gates, picked with ``gate=``:

* ``"significant"`` (default): fail when a scorer has more regressions than improvements
  and ``p < alpha``. The right default for anything judged by a model.
* ``"any"``: fail on any single regression. Strict; good for deterministic checks such as
  exact tool calls, where a flip is never noise.
* ``"max-drop"``: fail when a pass rate drops by more than ``max_drop`` (0.05 = 5 points).

Usage::

    result = compare(load_scores("baseline.scores.json"), load_scores("pr.scores.json"))
    print(result.format())
    raise SystemExit(0 if result.passed else 1)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from evalwatch.runner import format_ms
from evalwatch.scorers import Score, ScoreReport

__all__ = ["GATES", "CaseFlip", "Comparison", "ScorerDiff", "compare", "mcnemar_exact"]

GATES = ("significant", "any", "max-drop")
MARKER = "<!-- evalwatch-compare -->"
_MAX_MARKDOWN = 60_000  # GitHub caps comments at 65,536 characters


def mcnemar_exact(regressions: int, improvements: int) -> float:
    """Two-sided exact McNemar p-value: a binomial test on the discordant pairs."""
    n = regressions + improvements
    if n == 0:
        return 1.0
    k = min(regressions, improvements)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def min_detectable_flips(alpha: float) -> int:
    """Fewest one-way flips (and no flips back) that reach ``p < alpha``."""
    k = 1
    while mcnemar_exact(k, 0) >= alpha:
        k += 1
    return k


@dataclass(frozen=True)
class CaseFlip:
    case_id: str
    scorer: str
    before: str  # baseline reason
    after: str  # candidate reason


@dataclass(frozen=True)
class ScorerDiff:
    scorer: str
    paired: int  # cases scored (not skipped) in both runs
    baseline_passed: int
    candidate_passed: int
    regressions: tuple[CaseFlip, ...]
    improvements: tuple[CaseFlip, ...]
    baseline_mean: float | None
    candidate_mean: float | None
    p_value: float
    failed: bool = False
    status: str = ""

    @property
    def baseline_rate(self) -> float | None:
        return self.baseline_passed / self.paired if self.paired else None

    @property
    def candidate_rate(self) -> float | None:
        return self.candidate_passed / self.paired if self.paired else None

    @property
    def delta(self) -> float | None:
        if self.baseline_rate is None or self.candidate_rate is None:
            return None
        return self.candidate_rate - self.baseline_rate


@dataclass(frozen=True)
class Comparison:
    gate: str
    alpha: float
    max_drop: float
    scorers: tuple[ScorerDiff, ...]
    min_detectable_flips: int
    only_in_baseline: tuple[str, ...] = ()
    only_in_candidate: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    run_deltas: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    missing_scorers: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return not any(s.failed for s in self.scorers) and not self.missing_scorers

    @property
    def paired_cases(self) -> int:
        return max((s.paired for s in self.scorers), default=0)

    def headline(self) -> str:
        regressed = [s for s in self.scorers if s.failed]
        flips = sum(len(s.regressions) for s in self.scorers)
        gains = sum(len(s.improvements) for s in self.scorers)
        verdict = "PASS" if self.passed else "FAIL"
        text = f"{verdict}: {_n(flips, 'regression')}, {_n(gains, 'improvement')}"
        reasons = [f"{s.scorer} {s.status}" for s in regressed]
        reasons += [f"{name} missing from the candidate" for name in self.missing_scorers]
        if reasons:
            text += " (" + ", ".join(reasons) + ")"
        return text + f"; gate '{self.gate}'"

    def detectable_drop(self) -> float | None:
        n = self.paired_cases
        return self.min_detectable_flips / n if n else None

    def format(self, *, max_cases: int = 20) -> str:
        lines = [self.headline()]
        rows = [("scorer", "paired", "baseline", "candidate", "change", "p", "status")]
        for s in self.scorers:
            rows.append(
                (
                    s.scorer,
                    str(s.paired),
                    _pct(s.baseline_rate),
                    _pct(s.candidate_rate),
                    _points(s.delta),
                    f"{s.p_value:.2f}",
                    s.status,
                )
            )
        widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        for r in rows:
            numbers = zip(r[1:-1], widths[1:-1], strict=True)
            cells = [r[0].ljust(widths[0])] + [c.rjust(w) for c, w in numbers]
            lines.append("  ".join([*cells, r[-1]]).rstrip())
        shown = 0
        for s in self.scorers:
            for f in s.regressions:
                if shown < max_cases:
                    lines.append(f"regressed  {f.scorer}  {f.case_id}: {f.after}")
                shown += 1
        if shown > max_cases:
            lines.append(f"... and {shown - max_cases} more regressions")
        for s in self.scorers:
            for f in s.improvements[:max_cases]:
                lines.append(f"improved   {f.scorer}  {f.case_id}")
        lines.extend(f"{kind:<6} {text}" for kind, text in self._footnotes())
        return "\n".join(lines)

    def _footnotes(self) -> list[tuple[str, str]]:
        """``(kind, text)`` pairs: ``note`` (how much the test can detect), ``run`` (cost
        and latency changes, informational only) and ``warn``."""
        notes = []
        drop = self.detectable_drop()
        if drop is not None and self.gate == "significant":
            n, k = self.paired_cases, self.min_detectable_flips
            if k > n:
                text = (
                    f"with {n} paired cases no drop can be statistically significant (it takes "
                    f"{k} more regressions than improvements); add cases, or use --gate any "
                    "for checks that never flip by chance"
                )
            else:
                text = (
                    f"with {n} paired cases, a drop needs at least {k} more regressions than "
                    f"improvements to count (about {drop:.0%} of the set) at alpha {self.alpha}"
                )
            notes.append(("note", text))
        for key, (before, after) in self.run_deltas.items():
            if _fmt(key, before) != _fmt(key, after):  # hide changes too small to show
                notes.append(("run", f"{key}: {_fmt(key, before)} -> {_fmt(key, after)}"))
        if self.only_in_baseline:
            notes.append(("warn", f"{len(self.only_in_baseline)} cases only in the baseline"))
        if self.only_in_candidate:
            notes.append(("warn", f"{len(self.only_in_candidate)} cases only in the candidate"))
        notes.extend(("warn", w) for w in self.warnings)
        return notes

    def to_markdown(self, *, max_cases: int = 50) -> str:
        """Markdown for a PR comment or ``$GITHUB_STEP_SUMMARY``, under GitHub's size limit."""
        out = [MARKER, f"### evalwatch: {self.headline()}", ""]
        out.append("| scorer | paired | baseline | candidate | change | p | status |")
        out.append("|---|--:|--:|--:|--:|--:|---|")
        for s in self.scorers:
            out.append(
                f"| `{s.scorer}` | {s.paired} | {_pct(s.baseline_rate)} | "
                f"{_pct(s.candidate_rate)} | {_points(s.delta)} | {s.p_value:.2f} | {s.status} |"
            )
        out.append("")
        labels = {"note": "Note", "run": "Run", "warn": "Warning"}
        out += [f"- **{labels[kind]}:** {text}" for kind, text in self._footnotes()]
        flips = [f for s in self.scorers for f in s.regressions]
        if flips:
            out += ["", f"<details><summary>{len(flips)} regressed cases</summary>", ""]
            out += ["| case | scorer | before | after |", "|---|---|---|---|"]
            for f in flips[:max_cases]:
                out.append(
                    f"| `{f.case_id}` | `{f.scorer}` | {_cell(f.before)} | {_cell(f.after)} |"
                )
            if len(flips) > max_cases:
                out.append(f"\n... and {len(flips) - max_cases} more")
            out += ["", "</details>"]
        gains = [f for s in self.scorers for f in s.improvements]
        if gains:
            out += ["", f"<details><summary>{len(gains)} improved cases</summary>", ""]
            out += [f"- `{f.case_id}` ({f.scorer})" for f in gains[:max_cases]]
            out += ["", "</details>"]
        text = "\n".join(out) + "\n"
        if len(text) > _MAX_MARKDOWN:
            text = text[: _MAX_MARKDOWN - 200] + "\n\n... truncated; see the full report.\n"
        return text

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "headline": self.headline(),
            "gate": self.gate,
            "alpha": self.alpha,
            "max_drop": self.max_drop,
            "min_detectable_flips": self.min_detectable_flips,
            "scorers": [
                {
                    "scorer": s.scorer,
                    "paired": s.paired,
                    "baseline_pass_rate": s.baseline_rate,
                    "candidate_pass_rate": s.candidate_rate,
                    "change": s.delta,
                    "baseline_mean": s.baseline_mean,
                    "candidate_mean": s.candidate_mean,
                    "p_value": s.p_value,
                    "failed": s.failed,
                    "status": s.status,
                    "regressions": [f.case_id for f in s.regressions],
                    "improvements": [f.case_id for f in s.improvements],
                }
                for s in self.scorers
            ],
            "only_in_baseline": list(self.only_in_baseline),
            "only_in_candidate": list(self.only_in_candidate),
            "warnings": list(self.warnings),
            "run_deltas": {k: list(v) for k, v in self.run_deltas.items()},
        }


def compare(
    baseline: ScoreReport,
    candidate: ScoreReport,
    *,
    gate: str = "significant",
    alpha: float = 0.05,
    max_drop: float = 0.05,
    scorers: Sequence[str] | None = None,
) -> Comparison:
    """Compare two score reports of the same test set, case by case."""
    if gate not in GATES:
        raise ValueError(f"gate must be one of {', '.join(GATES)}")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if not 0 <= max_drop <= 1:
        raise ValueError("max_drop must be between 0 and 1 (0.05 is 5 points)")

    shared = [s for s in baseline.scorers if s in candidate.scorers]
    if scorers is not None:
        missing = [s for s in scorers if s not in shared]
        if missing:
            raise ValueError(f"scorer(s) not in both reports: {', '.join(missing)}")
        shared = list(scorers)
    if not shared:
        raise ValueError("the two reports have no scorer in common")
    warnings = []
    # A scorer that ran on the baseline but not on the candidate fails the gate, unless the
    # caller chose the scorers to compare: a check that silently stops running is not a pass.
    missing_scorers = tuple(
        name for name in baseline.scorers if name not in candidate.scorers and scorers is None
    )
    for name in baseline.scorers:
        if name not in candidate.scorers and scorers is not None:
            warnings.append(f"scorer {name} is only in the baseline; not compared")
    for name in candidate.scorers:
        if name not in baseline.scorers:
            warnings.append(f"scorer {name} is only in the candidate; not compared")

    before = {c.case_id: c for c in baseline.cases}
    after = {c.case_id: c for c in candidate.cases}
    common = [cid for cid in before if cid in after]
    if not common:
        raise ValueError("the two reports have no case in common; are they the same test set?")

    diffs = []
    for name in shared:
        paired = 0
        b_pass = c_pass = 0
        b_values, c_values = [], []
        down: list[CaseFlip] = []
        up: list[CaseFlip] = []
        for cid in before:
            b = before[cid][name]
            if b.passed is None:
                continue  # nothing to compare against
            if cid in after:
                c = after[cid][name]
                if c.passed is None:
                    c = replace(c, reason=f"now skipped: {c.reason}")
            else:
                c = Score(name, None, None, "missing from the candidate run")
            # A case that passed and is now skipped or missing counts as a regression: a
            # change that stops a check from running (empty retrieval, a failing judge)
            # must not pass the gate by making the cases disappear. A case that failed and
            # is now skipped tells us nothing, so it is left out.
            if c.passed is None and not b.passed:
                continue
            c_passed = bool(c.passed)
            paired += 1
            b_pass += b.passed
            c_pass += c_passed
            if b.value is not None and c.value is not None:
                b_values.append(b.value)
                c_values.append(c.value)
            if b.passed and not c_passed:
                down.append(CaseFlip(cid, name, b.reason, c.reason))
            elif c_passed and not b.passed:
                up.append(CaseFlip(cid, name, b.reason, c.reason))
        regressions, improvements = len(down), len(up)
        p = mcnemar_exact(regressions, improvements)
        diff = ScorerDiff(
            scorer=name,
            paired=paired,
            baseline_passed=b_pass,
            candidate_passed=c_pass,
            regressions=tuple(down),
            improvements=tuple(up),
            baseline_mean=sum(b_values) / len(b_values) if b_values else None,
            candidate_mean=sum(c_values) / len(c_values) if c_values else None,
            p_value=p,
        )
        failed, status = _judge(diff, gate, alpha, max_drop)
        diffs.append(replace(diff, failed=failed, status=status))

    return Comparison(
        gate=gate,
        alpha=alpha,
        max_drop=max_drop,
        scorers=tuple(diffs),
        min_detectable_flips=min_detectable_flips(alpha),
        only_in_baseline=tuple(cid for cid in before if cid not in after),
        only_in_candidate=tuple(cid for cid in after if cid not in before),
        warnings=tuple(warnings),
        missing_scorers=missing_scorers,
        run_deltas=_run_deltas(baseline.metadata.get("run"), candidate.metadata.get("run")),
    )


def _judge(d: ScorerDiff, gate: str, alpha: float, max_drop: float) -> tuple[bool, str]:
    worse = len(d.regressions) > len(d.improvements)
    better = len(d.improvements) > len(d.regressions)
    if not d.regressions and not d.improvements:
        return False, "unchanged"
    if gate == "any" and d.regressions:
        return True, f"regressed ({_n(len(d.regressions), 'case')})"
    if gate == "max-drop":
        drop = -(d.delta or 0.0)
        if drop > max_drop + 1e-12:
            return True, f"dropped {drop * 100:.1f} pts (limit {max_drop * 100:.1f})"
    if gate == "significant" and worse and d.p_value < alpha:
        return True, "regressed (significant)"
    if worse:
        return False, "worse, within noise" if gate == "significant" else "worse, within limit"
    if better:
        return False, "improved" if d.p_value < alpha else "better, within noise"
    return False, "mixed"


_RUN_KEYS = ("latency_p50_ms", "latency_p95_ms", "cost_usd", "errors")


def _run_deltas(before: Any, after: Any) -> dict[str, tuple[Any, Any]]:
    if not isinstance(before, dict) or not isinstance(after, dict):
        return {}
    return {
        k: (before.get(k), after.get(k))
        for k in _RUN_KEYS
        if before.get(k) is not None and after.get(k) is not None and before[k] != after[k]
    }


def _fmt(key: str, value: Any) -> str:
    if key.startswith("latency"):
        return format_ms(value)
    if key == "cost_usd":
        return f"${value:.4f}"
    return str(value)


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def _points(v: float | None) -> str:
    if v is None:
        return "n/a"
    return f"{v * 100:+.0f} pts" if round(v * 100) else "0 pts"


def _cell(text: str, limit: int = 120) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"
