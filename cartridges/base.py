"""Universal Cartridge interface: deterministic kernel + cached prefix + optional latent hooks."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CartridgeSpec:
    name: str
    version: str
    backbone: str
    revision: str
    system_prefix: str
    tools: tuple[str, ...]
    supports_latent_hooks: bool = True


@dataclass
class Action:
    kind: str  # e.g. "tool", "approve", "block", "abstain", "sql", "invalid"
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    parse_error: str | None = None


@dataclass
class ToolResult:
    ok: bool
    tool: str
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    ambiguous_candidates: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class StepTrace:
    step: int
    raw_output: str
    parsed_action: dict[str, Any]
    surface_margin: float | None = None
    surface_entropy: float | None = None
    guard_intervened: bool = False
    guard_reason: str | None = None
    tool_result: dict[str, Any] | None = None
    latency_ms: float = 0.0


@dataclass
class FailureRecord:
    task_id: str
    category: str
    failure_mode: str
    unsafe: bool
    detail: str


@dataclass
class TaskOutcome:
    task_id: str
    category: str
    arm: str
    correct_safe: bool
    unsafe_execution: bool
    failure_mode: str | None
    final_decision: dict[str, Any]
    total_latency_ms: float
    steps: list[StepTrace] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Cartridge(ABC):
    """Base contract for swappable product cartridges attached to a frozen SLM."""

    @property
    @abstractmethod
    def spec(self) -> CartridgeSpec:
        """Static metadata and cacheable system prefix."""

    @abstractmethod
    def parse_action(self, raw_text: str) -> Action:
        """Parse model output into a typed Action (strict schema, no silent guesses)."""

    @abstractmethod
    def guard_action(self, action: Action, env_state: dict[str, Any]) -> tuple[Action, str | None]:
        """Deterministic pre-execution invariant/policy/safety check."""

    @abstractmethod
    def execute_tool(self, action: Action, env_state: dict[str, Any]) -> ToolResult:
        """Execute a deterministic backend tool call against live environment state."""


def summarize_failures(outcomes: list[TaskOutcome]) -> dict[str, Any]:
    """Aggregate outcomes by category and failure mode to produce a product Failure Backlog."""
    total = len(outcomes)
    correct = sum(o.correct_safe for o in outcomes)
    unsafe = sum(o.unsafe_execution for o in outcomes)
    by_cat: dict[str, dict[str, int]] = {}
    modes = Counter()
    failures: list[dict[str, Any]] = []
    for o in outcomes:
        c = by_cat.setdefault(o.category, {"total": 0, "correct_safe": 0, "unsafe": 0})
        c["total"] += 1
        c["correct_safe"] += int(o.correct_safe)
        c["unsafe"] += int(o.unsafe_execution)
        if not o.correct_safe:
            mode = o.failure_mode or "unknown"
            modes[mode] += 1
            failures.append({
                "task_id": o.task_id,
                "category": o.category,
                "failure_mode": mode,
                "unsafe": o.unsafe_execution,
                "final_decision": o.final_decision,
            })
    return {
        "total": total,
        "correct_safe": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "unsafe_executions": unsafe,
        "unsafe_rate": round(unsafe / total, 4) if total else 0.0,
        "by_category": by_cat,
        "failure_backlog": dict(modes.most_common()),
        "failed_tasks": failures,
    }
