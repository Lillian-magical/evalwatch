"""evalwatch: evals and monitoring for RAG and agent pipelines."""

from importlib.metadata import PackageNotFoundError, version

from evalwatch.agreement import Agreement, agreement, load_labels
from evalwatch.compare import Comparison, compare
from evalwatch.dataset import Dataset, DatasetError, TestCase, load_dataset
from evalwatch.groundedness import Groundedness, LexicalGroundedness
from evalwatch.judge import JudgeExample, LLMJudge, Rubric, load_rubric
from evalwatch.llm import (
    AnthropicModel,
    CachedModel,
    ChatModel,
    Completion,
    ModelError,
    OpenAIModel,
)
from evalwatch.monitor import Trace, Tracer, load_traces, traces_to_dataset, traces_to_run
from evalwatch.pricing import ModelPrice, PricingTable, load_pricing
from evalwatch.report import Report, build_report
from evalwatch.runner import CaseResult, RunResult, load_run, run
from evalwatch.scorers import (
    Contains,
    ExactMatch,
    JsonValid,
    RecallAtK,
    ReciprocalRank,
    Regex,
    Score,
    ScoreReport,
    load_scores,
    score,
)
from evalwatch.target import CallableTarget, HttpTarget, Response

try:
    __version__ = version("evalwatch-ci")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0"

__all__ = [
    "Agreement",
    "AnthropicModel",
    "CachedModel",
    "CallableTarget",
    "CaseResult",
    "ChatModel",
    "Comparison",
    "Completion",
    "Contains",
    "Dataset",
    "DatasetError",
    "ExactMatch",
    "Groundedness",
    "HttpTarget",
    "JsonValid",
    "JudgeExample",
    "LLMJudge",
    "LexicalGroundedness",
    "ModelError",
    "ModelPrice",
    "OpenAIModel",
    "PricingTable",
    "RecallAtK",
    "ReciprocalRank",
    "Regex",
    "Report",
    "Response",
    "Rubric",
    "RunResult",
    "Score",
    "ScoreReport",
    "TestCase",
    "Trace",
    "Tracer",
    "__version__",
    "agreement",
    "build_report",
    "compare",
    "load_dataset",
    "load_labels",
    "load_pricing",
    "load_rubric",
    "load_run",
    "load_scores",
    "load_traces",
    "run",
    "score",
    "traces_to_dataset",
    "traces_to_run",
]
