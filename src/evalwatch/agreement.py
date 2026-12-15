"""How far to trust a judge: compare its verdicts with human labels.

Label 30-100 cases by hand as pass or fail, score the same run with the judge, then::

    a = agreement(report, load_labels("labels.yaml"), "judge:correct")
    print(a.format())

Accuracy alone flatters a judge when most cases pass, so the result also reports:

* **TPR**: of the cases a human passed, the share the judge passed too;
* **TNR**: of the cases a human failed, the share the judge failed too. A judge with a
  low TNR waves bad answers through, which is the failure that matters for a quality gate;
* **balanced accuracy**: the mean of TPR and TNR, which a judge can't game by always
  saying "pass";
* **Cohen's kappa**: agreement corrected for chance. Rough reading: above 0.8 strong,
  0.6-0.8 substantial, below 0.4 the judge or the rubric needs work.

TPR and TNR come with 95% Wilson intervals. With fewer than 30 labels of either kind
the intervals are wide, and the report says so.

Every disagreement is listed, because reading them is how a rubric gets better.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from evalwatch.scorers import ScoreReport

__all__ = ["Agreement", "agreement", "load_labels"]

_PASS = {"pass", "passed", "true", "yes", "1", "good"}
_FAIL = {"fail", "failed", "false", "no", "0", "bad"}


@dataclass(frozen=True)
class Agreement:
    scorer: str
    true_pos: int  # human pass, judge pass
    true_neg: int  # human fail, judge fail
    false_pos: int  # human fail, judge pass
    false_neg: int  # human pass, judge fail
    disagreements: tuple[tuple[str, bool, bool, str], ...]  # (case_id, human, judge, reason)
    unlabelled: int = 0  # judged cases with no human label
    unjudged: int = 0  # labelled cases the judge skipped or the run lacks

    @property
    def n(self) -> int:
        return self.true_pos + self.true_neg + self.false_pos + self.false_neg

    @property
    def accuracy(self) -> float | None:
        return (self.true_pos + self.true_neg) / self.n if self.n else None

    @property
    def tpr(self) -> float | None:
        positives = self.true_pos + self.false_neg
        return self.true_pos / positives if positives else None

    @property
    def tnr(self) -> float | None:
        negatives = self.true_neg + self.false_pos
        return self.true_neg / negatives if negatives else None

    @property
    def balanced_accuracy(self) -> float | None:
        if self.tpr is None or self.tnr is None:
            return None
        return (self.tpr + self.tnr) / 2

    @property
    def tpr_interval(self) -> tuple[float, float] | None:
        return _wilson(self.true_pos, self.true_pos + self.false_neg)

    @property
    def tnr_interval(self) -> tuple[float, float] | None:
        return _wilson(self.true_neg, self.true_neg + self.false_pos)

    @property
    def kappa(self) -> float | None:
        """Cohen's kappa; ``None`` when undefined (both raters gave one label only)."""
        n = self.n
        if not n:
            return None
        observed = (self.true_pos + self.true_neg) / n
        human_pass = (self.true_pos + self.false_neg) / n
        judge_pass = (self.true_pos + self.false_pos) / n
        chance = human_pass * judge_pass + (1 - human_pass) * (1 - judge_pass)
        if chance == 1:
            return None
        return (observed - chance) / (1 - chance)

    def as_dict(self) -> dict[str, Any]:
        return {
            "scorer": self.scorer,
            "n": self.n,
            "true_pos": self.true_pos,
            "true_neg": self.true_neg,
            "false_pos": self.false_pos,
            "false_neg": self.false_neg,
            "accuracy": self.accuracy,
            "tpr": self.tpr,
            "tnr": self.tnr,
            "tpr_interval": self.tpr_interval,
            "tnr_interval": self.tnr_interval,
            "balanced_accuracy": self.balanced_accuracy,
            "kappa": self.kappa,
            "unlabelled": self.unlabelled,
            "unjudged": self.unjudged,
            "disagreements": [
                {"case_id": c, "human": h, "judge": j, "reason": r}
                for c, h, j, r in self.disagreements
            ],
        }

    def format(self) -> str:
        def pct(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.0%}"

        def interval(ci: tuple[float, float] | None) -> str:
            return "" if ci is None else f" [{ci[0]:.0%}-{ci[1]:.0%}]"

        kappa = "n/a" if self.kappa is None else f"{self.kappa:.2f}"
        lines = [
            f"{self.scorer} vs human labels on {self.n} cases",
            f"accuracy {pct(self.accuracy)}, balanced {pct(self.balanced_accuracy)}, kappa {kappa}",
            f"TPR {pct(self.tpr)}{interval(self.tpr_interval)}, "
            f"TNR {pct(self.tnr)}{interval(self.tnr_interval)} (95% intervals)",
            "                judge pass  judge fail",
            f"human pass  {self.true_pos:>12}  {self.false_neg:>10}",
            f"human fail  {self.false_pos:>12}  {self.true_neg:>10}",
        ]
        positives, negatives = self.true_pos + self.false_neg, self.true_neg + self.false_pos
        if self.n and min(positives, negatives) < 30:
            lines.append(
                f"note: {positives} human passes and {negatives} human fails; label at least "
                "30 of each before relying on these numbers"
            )
        if self.unlabelled or self.unjudged:
            lines.append(
                f"not compared: {self.unlabelled} without a label, "
                f"{self.unjudged} labelled but not judged"
            )
        return "\n".join(lines)


def agreement(report: ScoreReport, labels: Mapping[str, bool], scorer: str) -> Agreement:
    """Compare one scorer's pass/fail verdicts in ``report`` with human ``labels``."""
    if scorer not in report.scorers:
        raise ValueError(f"no scorer {scorer!r} in this report; it has {', '.join(report.scorers)}")
    counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    disagreements = []
    judged = set()
    unlabelled = 0
    for case in report.cases:
        s = case[scorer]
        if s.passed is None:
            continue
        judged.add(case.case_id)
        if case.case_id not in labels:
            unlabelled += 1
            continue
        human, judge = labels[case.case_id], s.passed
        key = ("t" if human == judge else "f") + ("p" if judge else "n")
        counts[key] += 1
        if human != judge:
            disagreements.append((case.case_id, human, judge, s.reason))
    return Agreement(
        scorer=scorer,
        true_pos=counts["tp"],
        true_neg=counts["tn"],
        false_pos=counts["fp"],
        false_neg=counts["fn"],
        disagreements=tuple(disagreements),
        unlabelled=unlabelled,
        unjudged=len(set(labels) - judged),
    )


def _wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for a proportion; sensible even for tiny samples."""
    if total == 0:
        return None
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def load_labels(path: str | Path) -> dict[str, bool]:
    """Read human labels: a YAML/JSON mapping of case id to ``pass``/``fail``, or JSONL
    lines like ``{"id": "refund-method", "label": "fail"}``."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        raw: dict[str, Any] = {}
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                raw[str(item["id"])] = item["label"]
            except (json.JSONDecodeError, KeyError, TypeError):
                raise ValueError(
                    f"{path}: line {lineno} must be JSON with 'id' and 'label'"
                ) from None
    else:
        data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
        if not isinstance(data, Mapping):
            raise ValueError(f"{path}: expected a mapping of case id to pass/fail")
        raw = {str(k): v for k, v in data.items()}

    labels = {}
    for case_id, value in raw.items():
        word = str(value).strip().casefold()
        if word in _PASS:
            labels[case_id] = True
        elif word in _FAIL:
            labels[case_id] = False
        else:
            raise ValueError(f"{path}: label for {case_id!r} must be pass or fail, got {value!r}")
    return labels
