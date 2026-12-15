# Contributing to evalwatch

Thanks for helping. evalwatch is small on purpose: a test-set format, a runner, scorers, a regression gate, reports and a tracer. Changes that keep it small, dependable and easy to read are the most welcome.

## Set up

```bash
git clone https://github.com/noora-ekramy/evalwatch.git
cd evalwatch
uv sync
uv run pytest
```

Before you push:

```bash
uv run ruff check .
uv run ruff format .      # also formats the code blocks in README.md
uv run pytest
```

CI runs the same three commands on Python 3.11, 3.12 and 3.13, plus the regression gate on the example bot.

## Ground rules

- **No paid API calls in tests.** Use a fake model (see `tests/test_judge.py`). Tests that need a real provider go in `tests/test_live.py`, are marked `@pytest.mark.live`, and are skipped by default.
- **No new runtime dependencies** without discussing it in an issue first. The core install needs only `pyyaml`; provider SDKs are optional extras.
- **No telemetry**, ever.
- **Every number in the README comes from code in the repo.** If you change behaviour that the demo measures, rerun `uv run python examples/demo/run_demo.py` and commit the new `examples/demo/results/`; `tests/test_demo.py` fails until you do.
- A scorer that cannot judge a case returns a skipped score with a reason; it never counts as a pass. A failed model call is never a pass either.
- Error messages say what is wrong and how to fix it, with the file and line when there is one.

## Adding a scorer

A deterministic scorer subclasses `_Base` in `src/evalwatch/scorers.py` and implements `_score(case, result)`, returning `(value, reason)` or `(value, reason, details)`: a value between 0 and 1, or `None` to skip. Look at `RecallAtK` for a short example. Add it to `parse_scorer` if it should be usable from the CLI, add tests next to the others in `tests/test_scorers.py`, and a row to the scorer table in the README.

## Pull requests

- One change per pull request, with a short description of what and why.
- Include tests for new behaviour and for the bug you fixed.
- Update the README when you change what users see.

If you are unsure whether something fits, open an issue first and ask.
