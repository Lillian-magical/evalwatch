"""Reports for one scored run: a single-file HTML page, Markdown, and JUnit XML.

* **HTML** is one self-contained file (no CDN, no JavaScript framework), so it can be
  uploaded as a CI artifact or emailed and still open offline. It shows pass rates, score
  distributions, latency and cost, per-tag results, and every failing case with its input,
  reference answer, output and the scorer's reason.
* **Markdown** is the same summary in a form GitHub renders in a job summary or comment.
* **JUnit XML** makes each case a test, so GitLab, Jenkins and CircleCI show results in
  their own test views.

Build one with :func:`build_report`, then call ``to_html()``, ``to_markdown()`` or
``to_junit()``.
"""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from xml.etree import ElementTree as ET

from evalwatch.dataset import Dataset, TestCase
from evalwatch.runner import CaseResult, RunResult, format_ms
from evalwatch.scorers import Score, ScoreReport, ScorerSummary

__all__ = ["Report", "build_report"]

_BINS = 5


@dataclass(frozen=True)
class CaseView:
    case_id: str
    scores: tuple[Score, ...]
    case: TestCase | None = None
    result: CaseResult | None = None

    @property
    def failed(self) -> bool:
        return any(s.passed is False for s in self.scores)


@dataclass(frozen=True)
class Report:
    scores: ScoreReport
    cases: tuple[CaseView, ...]
    title: str

    # --- numbers --------------------------------------------------------------------------

    def summary(self) -> tuple[ScorerSummary, ...]:
        return self.scores.summary()

    def run_summary(self) -> dict[str, Any]:
        run = self.scores.metadata.get("run")
        return run if isinstance(run, dict) else {}

    def histogram(self, scorer: str) -> list[int]:
        """Counts of values in five equal bins from 0 to 1."""
        counts = [0] * _BINS
        for c in self.cases:
            for s in c.scores:
                if s.scorer == scorer and s.value is not None:
                    counts[min(int(s.value * _BINS), _BINS - 1)] += 1
        return counts

    def by_tag(self) -> list[tuple[str, int, dict[str, float | None]]]:
        """``(tag, cases, {scorer: pass rate})`` for every tag, when the dataset is known."""
        tags: dict[str, list[CaseView]] = {}
        for c in self.cases:
            for tag in c.case.tags if c.case else ():
                tags.setdefault(tag, []).append(c)
        rows = []
        for tag in sorted(tags):
            views = tags[tag]
            rates: dict[str, float | None] = {}
            for name in self.scores.scorers:
                judged = [s for v in views for s in v.scores if s.scorer == name and not s.skipped]
                rates[name] = sum(bool(s.passed) for s in judged) / len(judged) if judged else None
            rows.append((tag, len(views), rates))
        return rows

    def failures(self) -> list[CaseView]:
        return [c for c in self.cases if c.failed]

    # --- Markdown -------------------------------------------------------------------------

    def to_markdown(self, *, max_failures: int = 30) -> str:
        out = [f"### {self.title}", ""]
        out += _summary_lines(self.run_summary(), markdown=True)
        out += ["", "| scorer | scored | skipped | pass rate | mean |", "|---|--:|--:|--:|--:|"]
        for s in self.summary():
            out.append(
                f"| `{s.scorer}` | {s.scored} | {s.skipped} | {_pct(s.pass_rate)} | "
                f"{_num(s.mean)} |"
            )
        tags = self.by_tag()
        if tags:
            names = self.scores.scorers
            out += ["", "| tag | cases | " + " | ".join(f"`{n}`" for n in names) + " |"]
            out.append("|---|--:|" + "--:|" * len(names))
            for tag, n, rates in tags:
                cells = " | ".join(_pct(rates[name]) for name in names)
                out.append(f"| {tag} | {n} | {cells} |")
        failures = self.failures()
        if failures:
            out += ["", f"<details><summary>{len(failures)} failing cases</summary>", ""]
            out += ["| case | scorer | reason |", "|---|---|---|"]
            for c in failures[:max_failures]:
                for sc in c.scores:
                    if sc.passed is False:
                        out.append(f"| `{c.case_id}` | `{sc.scorer}` | {_cell(sc.reason)} |")
            if len(failures) > max_failures:
                out.append(f"\n... and {len(failures) - max_failures} more")
            out += ["", "</details>"]
        return "\n".join(out) + "\n"

    # --- JUnit ----------------------------------------------------------------------------

    def to_junit(self) -> str:
        """One ``<testsuite>`` per scorer, one ``<testcase>`` per case."""
        root = ET.Element("testsuites", name=self.title)
        latency = {c.case_id: (c.result.latency_ms if c.result else 0.0) for c in self.cases}
        for summary in self.summary():
            suite = ET.SubElement(
                root,
                "testsuite",
                name=summary.scorer,
                tests=str(summary.scored + summary.skipped),
                failures=str(summary.scored - summary.passed),
                skipped=str(summary.skipped),
            )
            for c in self.cases:
                s = next(x for x in c.scores if x.scorer == summary.scorer)
                case = ET.SubElement(
                    suite,
                    "testcase",
                    classname=summary.scorer,
                    name=c.case_id,
                    time=f"{latency[c.case_id] / 1000:.3f}",
                )
                if s.skipped:
                    ET.SubElement(case, "skipped", message=s.reason)
                elif not s.passed:
                    ET.SubElement(case, "failure", message=s.reason).text = s.reason
        ET.indent(root)
        return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, "unicode") + "\n"

    # --- HTML -----------------------------------------------------------------------------

    def to_html(self) -> str:
        e = html.escape
        parts = [_HTML_HEAD.format(title=e(self.title)), f"<h1>{e(self.title)}</h1>"]
        meta = _summary_lines(self.run_summary(), markdown=False)
        meta.append(f"Scored run started {e(self.scores.run_started_at)}")
        parts.append('<p class="meta">' + " · ".join(e(m) for m in meta) + "</p>")

        parts.append('<section class="cards">')
        for s in self.summary():
            hist = self.histogram(s.scorer)
            top = max(hist) or 1
            bars = "".join(
                f'<span class="bar" style="height:{max(4, round(40 * n / top))}px" '
                f'title="{_bin_label(i)}: {n} cases"></span>'
                for i, n in enumerate(hist)
            )
            rate = "n/a" if s.pass_rate is None else f"{s.pass_rate:.0%}"
            parts.append(
                f'<div class="card"><div class="name">{e(s.scorer)}</div>'
                f'<div class="rate">{rate}</div>'
                f'<div class="sub">{s.passed}/{s.scored} pass · mean {_num(s.mean)}'
                f" · {s.skipped} skipped</div>"
                f'<div class="hist" aria-label="score distribution, 0 to 1">{bars}</div></div>'
            )
        parts.append("</section>")

        tags = self.by_tag()
        if tags:
            names = self.scores.scorers
            head = "".join(f"<th>{e(n)}</th>" for n in names)
            parts.append(f"<h2>By tag</h2><table><tr><th>tag</th><th>cases</th>{head}</tr>")
            for tag, n, rates in tags:
                cells = "".join(f"<td>{_pct(rates[name])}</td>" for name in names)
                parts.append(f"<tr><td>{e(tag)}</td><td>{n}</td>{cells}</tr>")
            parts.append("</table>")

        failures = self.failures()
        parts.append(f"<h2>Failing cases ({len(failures)})</h2>")
        if not failures:
            parts.append("<p>None.</p>")
        for c in failures:
            parts.append(_case_html(c))

        passing = [c for c in self.cases if not c.failed]
        if passing:
            parts.append(f"<details><summary>Other cases ({len(passing)})</summary>")
            parts.extend(_case_html(c) for c in passing)
            parts.append("</details>")
        parts.append("<footer>Generated by evalwatch.</footer></main></body></html>")
        return "\n".join(parts) + "\n"


def build_report(
    scores: ScoreReport,
    *,
    run: RunResult | None = None,
    dataset: Dataset | Sequence[TestCase] | None = None,
    title: str | None = None,
) -> Report:
    """Join scores with the run's outputs and the dataset's cases, when available."""
    cases_by_id = {c.id: c for c in dataset} if dataset is not None else {}
    results_by_id = {r.case_id: r for r in run} if run is not None else {}
    views = tuple(
        CaseView(c.case_id, c.scores, cases_by_id.get(c.case_id), results_by_id.get(c.case_id))
        for c in scores.cases
    )
    return Report(scores, views, title or f"evalwatch: {scores.dataset}")


# --- helpers --------------------------------------------------------------------------------


def _summary_lines(run: dict[str, Any], *, markdown: bool) -> list[str]:
    if not run:
        return []
    lines = [f"{run.get('cases', 0)} cases, {run.get('errors', 0)} errors"]
    p50, p95 = run.get("latency_p50_ms"), run.get("latency_p95_ms")
    if p50 is not None and p95 is not None:
        lines.append(f"latency p50 {format_ms(p50)}, p95 {format_ms(p95)}")
    cost = run.get("cost_usd")
    if cost is not None:
        lines.append(f"cost ${cost:.4f}")
    tokens = (run.get("input_tokens"), run.get("output_tokens"))
    if any(tokens):
        lines.append(f"tokens in {tokens[0]}, out {tokens[1]}")
    return [f"- {line}" for line in lines] if markdown else lines


def _case_html(c: CaseView) -> str:
    e = html.escape
    status = "fail" if c.failed else "pass"
    rows = []
    for s in c.scores:
        label = "skip" if s.skipped else ("pass" if s.passed else "fail")
        rows.append(
            f'<tr><td><span class="tag {label}">{label}</span></td><td>{e(s.scorer)}</td>'
            f"<td>{_num(s.value)}</td><td>{e(s.reason)}</td></tr>"
        )
        claims = (s.details or {}).get("claims") if isinstance(s.details, dict) else None
        if claims:
            items = "".join(
                f'<li><span class="tag {_claim_class(cl.get("label"))}">'
                f"{e(str(cl.get('label', '')).replace('_', ' '))}</span> "
                f"{e(str(cl.get('claim', '')))}"
                + (f" <q>{e(str(cl['evidence']))}</q>" if cl.get("evidence") else "")
                + "</li>"
                for cl in claims
            )
            rows.append(f'<tr><td></td><td colspan="3"><ul class="claims">{items}</ul></td></tr>')
    blocks = []
    if c.case is not None:
        blocks.append(("Input", _text(c.case.input)))
        if c.case.expected is not None:
            blocks.append(("Reference", _text(c.case.expected)))
    if c.result is not None:
        blocks.append(
            ("Error" if c.result.error else "Output", c.result.error or _text(c.result.output))
        )
        if c.result.retrieved_ids:
            blocks.append(("Retrieved", ", ".join(c.result.retrieved_ids)))
    body = "".join(f"<div><h4>{e(k)}</h4><pre>{e(v)}</pre></div>" for k, v in blocks)
    return (
        f'<article class="case {status}" id="case-{e(c.case_id)}">'
        f'<h3>{e(c.case_id)}</h3><div class="io">{body}</div>'
        f"<table>{''.join(rows)}</table></article>"
    )


def _claim_class(label: Any) -> str:
    return {"supported": "pass", "contradicted": "fail"}.get(str(label), "skip")


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "\n".join(f"- {v}" for v in value)
    return json.dumps(value, indent=2, ensure_ascii=False)


def _bin_label(i: int) -> str:
    lo, hi = i / _BINS, (i + 1) / _BINS
    return f"{lo:.1f}-{hi:.1f}"


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def _num(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.2f}"


def md_cell(text: str, limit: int = 160) -> str:
    """Untrusted text made safe for one Markdown table cell in a PR comment or summary.

    Model outputs and reasons end up here, so: no raw HTML (it could close a <details>
    block), no images (they load remote URLs), no @mentions (they notify people), and no
    pipes (they split the cell).
    """
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    text = html.escape(text, quote=False).replace("|", "\\|").replace("![", "!\\[")
    return text.replace("@", "@\u200b")


_cell = md_cell


_HTML_HEAD = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#6b6b70; --line:#e4e4e7; --card:#f7f7f8;
  --pass:#1a7f37; --pass-bg:#e6f4ea; --fail:#b42318; --fail-bg:#fdecea;
  --skip:#6b6b70; --skip-bg:#eeeef0; --bar:#4b5bd6; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#111113; --fg:#ececef; --muted:#9a9aa3;
  --line:#2a2a2f; --card:#19191c; --pass:#5ad17a; --pass-bg:#12321c; --fail:#ff8a80;
  --fail-bg:#3a1513; --skip:#9a9aa3; --skip-bg:#26262a; --bar:#8b97ff; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg);
  font:15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
main {{ max-width:1040px; margin:0 auto; padding:32px 20px 64px; }}
h1 {{ font-size:24px; margin:0 0 4px; }} h2 {{ font-size:18px; margin:32px 0 12px; }}
h3 {{ font-size:15px; margin:0 0 8px; font-family:ui-monospace, Menlo, monospace; }}
h4 {{ font-size:12px; margin:0 0 4px; color:var(--muted); text-transform:uppercase;
  letter-spacing:.04em; }}
.meta {{ color:var(--muted); margin:0 0 24px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(220px, 1fr)); gap:12px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px;
  padding:14px; }}
.card .name {{ font-family:ui-monospace, Menlo, monospace; font-size:13px; }}
.card .rate {{ font-size:28px; font-weight:600; margin:4px 0; }}
.card .sub {{ color:var(--muted); font-size:13px; }}
.hist {{ display:flex; align-items:flex-end; gap:4px; height:44px; margin-top:10px; }}
.bar {{ flex:1; background:var(--bar); border-radius:3px 3px 0 0; opacity:.85; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; }}
th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--line);
  vertical-align:top; }}
th {{ color:var(--muted); font-weight:500; }}
.case {{ border:1px solid var(--line); border-radius:10px; padding:14px; margin:0 0 12px; }}
.case.fail {{ border-left:4px solid var(--fail); }}
.io {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:12px;
  margin-bottom:8px; }}
pre {{ margin:0; white-space:pre-wrap; word-break:break-word; background:var(--card);
  border-radius:6px; padding:8px; font-size:13px; }}
.tag {{ display:inline-block; font-size:12px; font-weight:600; padding:1px 8px;
  border-radius:999px; }}
.tag.pass {{ color:var(--pass); background:var(--pass-bg); }}
.tag.fail {{ color:var(--fail); background:var(--fail-bg); }}
.tag.skip {{ color:var(--skip); background:var(--skip-bg); }}
.claims {{ margin:0; padding-left:18px; }} .claims li {{ margin:2px 0; }}
q {{ color:var(--muted); }}
details > summary {{ cursor:pointer; margin:16px 0 12px; color:var(--muted); }}
footer {{ margin-top:40px; color:var(--muted); font-size:13px; }}
</style></head><body><main>"""
