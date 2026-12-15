from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalwatch import Score, ScoreReport, compare
from evalwatch.cli import main
from evalwatch.compare import MARKER, mcnemar_exact, min_detectable_flips
from evalwatch.scorers import CaseScores


def report(
    passes: dict[str, bool | None], scorer: str = "judge:correct", run: dict | None = None
) -> ScoreReport:
    cases = tuple(
        CaseScores(
            cid,
            (
                Score(
                    scorer,
                    None if ok is None else float(ok),
                    ok,
                    "skipped" if ok is None else ("good" if ok else f"bad answer for {cid}"),
                ),
            ),
        )
        for cid, ok in passes.items()
    )
    return ScoreReport("ds", "t0", (scorer,), cases, metadata={"run": run} if run else {})


def flips(n: int, regress: int, improve: int) -> tuple[ScoreReport, ScoreReport]:
    """n cases; the first ``regress`` go pass->fail, the next ``improve`` go fail->pass."""
    before, after = {}, {}
    for i in range(n):
        cid = f"c{i:02d}"
        if i < regress:
            before[cid], after[cid] = True, False
        elif i < regress + improve:
            before[cid], after[cid] = False, True
        else:
            before[cid] = after[cid] = True
    return report(before), report(after)


# --- statistics -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("b", "c", "expected"),
    [
        (0, 0, 1.0),
        (1, 0, 1.0),
        (5, 0, 0.0625),  # 2 * 0.5**5
        (6, 0, 0.03125),
        (10, 2, 0.0386),  # 2 * P(X <= 2), X ~ Bin(12, 0.5) = 2 * 79 / 4096
        (3, 3, 1.0),
    ],
)
def test_mcnemar_exact_matches_known_values(b, c, expected):
    assert mcnemar_exact(b, c) == pytest.approx(expected, abs=1e-4)
    assert mcnemar_exact(b, c) == mcnemar_exact(c, b)


def test_min_detectable_flips():
    assert min_detectable_flips(0.05) == 6
    assert min_detectable_flips(0.01) == 8


# --- gates ----------------------------------------------------------------------------------


def test_significant_regression_fails_the_default_gate():
    result = compare(*flips(50, regress=8, improve=1))
    assert not result.passed
    s = result.scorers[0]
    assert (len(s.regressions), len(s.improvements), s.paired) == (8, 1, 50)
    assert s.status == "regressed (significant)"
    assert s.delta == pytest.approx(-7 / 50)
    assert result.headline().startswith("FAIL: 8 regressions, 1 improvement ")


def test_small_drop_within_noise_passes_the_default_gate():
    result = compare(*flips(50, regress=3, improve=1))
    assert result.passed
    assert result.scorers[0].status == "worse, within noise"
    assert "a drop needs at least 6 more regressions" in result.format()


def test_any_gate_fails_on_a_single_regression():
    result = compare(*flips(50, regress=1, improve=4), gate="any")
    assert not result.passed
    assert result.scorers[0].status == "regressed (1 case)"
    assert result.headline().startswith("FAIL: 1 regression, 4 improvements")


def test_max_drop_gate():
    base, cand = flips(20, regress=2, improve=0)  # -10 points
    assert not compare(base, cand, gate="max-drop", max_drop=0.05).passed
    assert compare(base, cand, gate="max-drop", max_drop=0.10).passed
    assert "dropped 10.0 pts" in compare(base, cand, gate="max-drop").scorers[0].status


def test_unchanged_and_improved():
    same = report({"a": True, "b": False})
    assert compare(same, same).scorers[0].status == "unchanged"
    result = compare(*flips(30, regress=0, improve=7))
    assert result.passed
    assert result.scorers[0].status == "improved"


def test_skips_pair_only_when_a_passing_case_is_lost():
    # a: pass->fail, b: skip->pass (no baseline), c: pass->skip (lost), d: fail->skip
    result = compare(
        report({"a": True, "b": None, "c": True, "d": False}),
        report({"a": False, "b": True, "c": None, "d": None}),
    )
    diff = result.scorers[0]
    assert diff.paired == 2
    assert [f.case_id for f in diff.regressions] == ["a", "c"]
    assert diff.regressions[1].after.startswith("now skipped")


def test_a_candidate_that_skips_everything_fails_the_gate():
    base = report({f"c{i}": True for i in range(20)})
    cand = report({f"c{i}": None for i in range(20)})
    for gate in ("significant", "any", "max-drop"):
        assert not compare(base, cand, gate=gate).passed


def test_cases_missing_from_the_candidate_count_as_regressions():
    base = report({f"c{i}": True for i in range(10)})
    cand = report({"c0": True})
    result = compare(base, cand, gate="any")
    assert not result.passed
    assert len(result.scorers[0].regressions) == 9
    assert result.scorers[0].regressions[0].after == "missing from the candidate run"


def test_a_scorer_missing_from_the_candidate_fails_unless_scorers_are_chosen():
    base = ScoreReport(
        "ds",
        "t0",
        ("judge:correct", "exact"),
        (CaseScores("a", (Score("judge:correct", 1.0, True), Score("exact", 1.0, True))),),
    )
    cand = report({"a": True})
    result = compare(base, cand, gate="any")
    assert not result.passed
    assert "exact missing from the candidate" in result.headline()
    assert compare(base, cand, gate="any", scorers=["judge:correct"]).passed


def test_case_and_scorer_mismatches_are_reported():
    base = report({"a": True, "b": True})
    cand = report({"b": True, "c": True})
    result = compare(base, cand)
    assert result.only_in_baseline == ("a",)
    assert result.only_in_candidate == ("c",)
    with pytest.raises(ValueError, match="no scorer in common"):
        compare(base, report({"a": True}, scorer="exact"))
    with pytest.raises(ValueError, match="no case in common"):
        compare(report({"a": True}), report({"z": True}))
    with pytest.raises(ValueError, match="not in both"):
        compare(base, cand, scorers=["exact"])


def test_bad_settings():
    base, cand = flips(5, 1, 0)
    with pytest.raises(ValueError, match="gate"):
        compare(base, cand, gate="vibes")
    with pytest.raises(ValueError, match="alpha"):
        compare(base, cand, alpha=0)
    with pytest.raises(ValueError, match="max_drop"):
        compare(base, cand, max_drop=5)


def test_cost_and_latency_changes_are_shown_but_never_fail():
    run_a = {"latency_p95_ms": 800.0, "cost_usd": 0.10, "errors": 0}
    run_b = {"latency_p95_ms": 1600.0, "cost_usd": 0.30, "errors": 0}
    result = compare(report({"a": True}, run=run_a), report({"a": True}, run=run_b))
    assert result.passed
    text = result.format()
    assert "run    latency_p95_ms: 800 ms -> 1600 ms" in text
    assert "run    cost_usd: $0.1000 -> $0.3000" in text


# --- output ---------------------------------------------------------------------------------


def test_text_report_lists_regressed_cases_with_reasons():
    text = compare(*flips(50, regress=8, improve=1)).format(max_cases=3)
    assert "regressed  judge:correct  c00: bad answer for c00" in text
    assert "... and 5 more regressions" in text
    assert "improved   judge:correct  c08" in text


def test_markdown_has_marker_table_and_collapsed_cases():
    md = compare(*flips(50, regress=8, improve=1)).to_markdown()
    assert md.startswith(MARKER)
    assert "| `judge:correct` | 50 | 98% | 84% | -14 pts | 0.04 | regressed (significant) |" in md
    assert "<details><summary>8 regressed cases</summary>" in md
    assert "| `c00` | `judge:correct` | good | bad answer for c00 |" in md


def test_markdown_escapes_pipes_and_stays_under_githubs_limit():
    before = {f"c{i}": True for i in range(3000)}
    after = {f"c{i}": False for i in range(3000)}
    md = compare(report(before), report(after)).to_markdown(max_cases=3000)
    assert len(md) <= 60_000
    assert md.rstrip().endswith("truncated; see the full report.")
    base = report({"a": True})
    cand = ScoreReport(
        "ds",
        "t0",
        ("judge:correct",),
        (CaseScores("a", (Score("judge:correct", 0.0, False, "x | y"),)),),
    )
    assert "x \\| y" in compare(base, cand).to_markdown()


def test_as_dict_is_json():
    data = compare(*flips(10, 2, 1)).as_dict()
    assert json.loads(json.dumps(data))["scorers"][0]["regressions"] == ["c00", "c01"]


# --- CLI ------------------------------------------------------------------------------------


def test_cli_compare_exit_codes_and_outputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    base, cand = flips(50, regress=8, improve=1)
    b, c = base.save(tmp_path / "b.json"), cand.save(tmp_path / "c.json")
    md, js = tmp_path / "summary.md", tmp_path / "cmp.json"
    md.write_text("earlier step output\n")

    assert main(["compare", str(b), str(c), "--markdown", str(md), "--json", str(js)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("FAIL: 8 regressions")
    assert md.read_text().startswith("earlier step output\n" + MARKER)  # appended
    assert json.loads(js.read_text())["passed"] is False

    assert main(["compare", str(b), str(b)]) == 0
    assert main(["compare", str(b), str(c), "--gate", "max-drop", "--max-drop", "20"]) == 0
    assert main(["compare", str(b), str(tmp_path / "missing.json")]) == 2


def test_tiny_sets_say_plainly_that_nothing_can_be_significant():
    text = compare(*flips(4, regress=1, improve=0)).format()
    assert "with 4 paired cases no drop can be statistically significant" in text
    assert "use --gate any" in text


def test_run_changes_too_small_to_show_are_hidden():
    a = report({"a": True}, run={"latency_p50_ms": 0.041, "cost_usd": 0.1})
    b = report({"a": True}, run={"latency_p50_ms": 0.044, "cost_usd": 0.1})
    assert "latency" not in compare(a, b).format()


def test_markdown_cells_cannot_inject_html_images_or_mentions():
    base = report({"a": True})
    evil = "@octocat </details><img src=x> ![t](http://e.x/p.png)"
    cand = ScoreReport(
        "ds",
        "t0",
        ("judge:correct",),
        (CaseScores("a", (Score("judge:correct", 0.0, False, evil),)),),
    )
    md = compare(base, cand).to_markdown()
    assert "</details><img" not in md
    assert "@octocat" not in md
    assert "![t]" not in md
    assert "&lt;/details&gt;" in md
