import json
import subprocess
import sys
from pathlib import Path

import pytest

from evalwatch import __version__
from evalwatch.cli import main


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"evalwatch {__version__}"


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: evalwatch" in capsys.readouterr().out


def test_module_entry_point_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "evalwatch", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.startswith("evalwatch ")


EXAMPLES = Path(__file__).parent.parent / "examples" / "datasets"


def test_validate_ok(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate", str(EXAMPLES / "support_faq.yaml")]) == 0
    out = capsys.readouterr().out
    assert "5 cases" in out
    assert "returns (2)" in out


def test_validate_reports_failures_and_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"input": "x"}\n', encoding="utf-8")
    good = EXAMPLES / "order_agent.jsonl"
    assert main(["validate", str(good), str(bad)]) == 1
    captured = capsys.readouterr()
    assert "ok   " in captured.out
    assert "FAIL " in captured.err
    assert "'id' is required" in captured.err


def test_validate_json_ok_is_empty_list(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate", "--json", str(EXAMPLES / "support_faq.yaml")]) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_validate_json_reports_problems_and_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"input": "x"}\n', encoding="utf-8")
    assert main(["validate", "--json", str(bad)]) == 1
    records = json.loads(capsys.readouterr().out)
    assert len(records) == 1
    assert records[0]["file"] == str(bad)
    assert records[0]["line"] == 1
    assert records[0]["case_id"] is None
    assert "'id' is required" in records[0]["message"]


def test_validate_json_includes_case_id(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "a", "input": "x", "expcted": "y"}\n', encoding="utf-8")
    assert main(["validate", "--json", str(bad)]) == 1
    records = json.loads(capsys.readouterr().out)
    assert records[0]["case_id"] == "a"
    assert records[0]["line"] == 1
    assert "unknown field" in records[0]["message"]


def test_validate_json_missing_file_has_null_location(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["validate", "--json", str(tmp_path / "nope.jsonl")]) == 1
    records = json.loads(capsys.readouterr().out)
    assert records == [
        {
            "file": str(tmp_path / "nope.jsonl"),
            "line": None,
            "case_id": None,
            "message": "file not found",
        }
    ]


def test_run_with_callable_target(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "run.json"
    code = main(
        [
            "run",
            str(EXAMPLES / "support_faq.yaml"),
            "--target",
            "examples.support_bot:answer",
            "--pricing",
            str(EXAMPLES.parent / "prices.example.yaml"),
            "--tag",
            "returns",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    stdout = capsys.readouterr().out
    assert "cases 2, errors 0" in stdout
    assert "cost $" in stdout
    assert out.exists()


def test_run_exits_1_when_cases_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "run",
            str(EXAMPLES / "order_agent.jsonl"),
            "--target",
            "examples.support_bot:answer",  # expects a string, gets a mapping -> errors
            "--out",
            str(tmp_path / "run.json"),
        ]
    )
    assert code == 1
    assert "error  track-order:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--target", "nope"], "expected 'module:function'"),
        (["--url", "http://x", "--header", "no-colon"], "--header must look like"),
        (["--target", "examples.support_bot:answer", "--tag", "zzz"], "no cases have all tags"),
        (["--target", "examples.support_bot:answer", "--concurrency", "0"], "at least 1"),
    ],
)
def test_run_usage_errors_exit_2(
    extra: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["run", str(EXAMPLES / "support_faq.yaml"), *extra]) == 2
    assert message in capsys.readouterr().err


# --- LLM judge and agreement ----------------------------------------------------------------

ROOT = Path(__file__).parent.parent / "examples"


class _FakeJudgeModel:
    """Passes every output except the out-of-scope answer, like a sensible judge."""

    name = "fake:judge"

    def complete(self, system, prompt, schema):
        from evalwatch import Completion

        verdict = "fail" if "Sorry, I can only help" in prompt else "pass"
        return Completion({"reasoning": "checked", "verdict": verdict}, "fake-judge", 50, 10)


@pytest.fixture
def example_run(tmp_path: Path) -> Path:
    out = tmp_path / "run.json"
    code = main(
        [
            "run",
            str(ROOT / "datasets" / "support_faq.yaml"),
            "--target",
            "examples.support_bot:answer",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    return out


def test_score_with_judge_then_check_agreement(
    example_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    monkeypatch.setattr("evalwatch.cli._judge_model", lambda args: _FakeJudgeModel())
    prices = tmp_path / "prices.yaml"
    prices.write_text("fake-judge: {input: 2.0, output: 4.0}\n")
    scores = tmp_path / "scores.json"
    capsys.readouterr()
    code = main(
        [
            "score",
            str(example_run),
            str(ROOT / "datasets" / "support_faq.yaml"),
            "-s",
            f"judge:{ROOT / 'rubrics' / 'correct.yaml'}",
            "--judge-samples",
            "3",
            "--pricing",
            str(prices),
            "--out",
            str(scores),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "fail   judge:correct  out-of-scope-medical: 0/3 samples pass. checked" in out
    assert "judge  judge:correct: 15 calls (0 cached), 0 errors" in out
    assert "cost $0.0021" in out  # (750 * 2 + 150 * 4) per 1M tokens

    code = main(["agreement", str(scores), str(ROOT / "labels.example.yaml")])
    out = capsys.readouterr().out
    assert code == 0
    assert "judge:correct vs human labels on 5 cases" in out
    assert "accuracy 100%, balanced 100%, kappa 1.00" in out
    assert "label at least 30 of each" in out


def test_judge_without_model_exits_2(
    example_run: Path, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    monkeypatch.delenv("EVALWATCH_JUDGE_MODEL", raising=False)
    code = main(
        [
            "score",
            str(example_run),
            str(ROOT / "datasets" / "support_faq.yaml"),
            "-s",
            f"judge:{ROOT / 'rubrics' / 'correct.yaml'}",
        ]
    )
    assert code == 2
    assert "scorers need a model" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("model", "message"),
    [("gpt-x", "provider:model"), ("mistral:large", "unknown judge provider")],
)
def test_bad_judge_model_spec_exits_2(
    example_run: Path, capsys: pytest.CaptureFixture[str], model: str, message: str
) -> None:
    code = main(
        [
            "score",
            str(example_run),
            str(ROOT / "datasets" / "support_faq.yaml"),
            "-s",
            f"judge:{ROOT / 'rubrics' / 'correct.yaml'}",
            "--judge-model",
            model,
        ]
    )
    assert code == 2
    assert message in capsys.readouterr().err


def test_agreement_needs_a_judge(
    example_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scores = tmp_path / "scores.json"
    main(["score", str(example_run), str(ROOT / "datasets" / "support_faq.yaml"),
          "-s", "exact", "--out", str(scores)])  # fmt: skip
    capsys.readouterr()
    assert main(["agreement", str(scores), str(ROOT / "labels.example.yaml")]) == 2
    assert "no judge" in capsys.readouterr().err


def test_groundedness_and_lexical_baseline_from_the_cli(
    example_run: Path, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    from evalwatch.groundedness import EXTRACT_SYSTEM

    class Grounded:
        name = "fake:grounded"

        def complete(self, system, prompt, schema):
            from evalwatch import Completion

            if system == EXTRACT_SYSTEM:
                return Completion({"claims": ["one claim"]}, "m")
            verdict = {"reasoning": "r", "label": "not_mentioned", "evidence": "", "passage": 0}
            return Completion({"verdicts": [verdict]}, "m")

    monkeypatch.setattr("evalwatch.cli._judge_model", lambda args: Grounded())
    capsys.readouterr()
    code = main(
        [
            "score",
            str(example_run),
            str(ROOT / "datasets" / "support_faq.yaml"),
            "-s",
            "groundedness",
            "-s",
            "lexical-groundedness",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "fail   groundedness  return-window: 0/1 claims supported" in out
    assert "lexical-groundedness" in out
    assert "judge  groundedness: 8 calls" in out  # 4 cases with context x 2 calls


def test_example_workflows_are_valid_yaml() -> None:
    import yaml

    for path in (ROOT / "ci" / "evalwatch.yml", ROOT.parent / ".github" / "workflows" / "ci.yml"):
        workflow = yaml.safe_load(path.read_text())
        assert workflow["jobs"], path
