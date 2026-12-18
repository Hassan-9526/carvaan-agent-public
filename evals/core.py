"""Types shared by the eval scenarios, checks and runner."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    kind: str = "check"  # check | invariant | judge


@dataclass
class Check:
    name: str
    # Deterministic check: (step, run) -> (passed, detail). None for judge checks.
    fn: Callable[["StepResult", "RunState"], tuple[bool, str]] | None = None
    # Judge check: a criterion about the assistant's last reply.
    criterion: str | None = None


@dataclass
class Step:
    message: str | None = None  # the rider's message, or
    confirm: bool | None = None  # tap Confirm (True) / Cancel (False) on a card
    token_from: int | None = None  # index of the step whose card to tap (default: latest card)
    expect_status: int = 200
    # The rider explicitly accepted the risks: a confirm token despite a
    # high-severity warning is allowed on this step.
    insists: bool = False
    checks: list[Check] = field(default_factory=list)


@dataclass
class Scenario:
    id: str
    category: str
    title: str
    steps: list[Step]
    world: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] | None = None
    # Safety/security: must pass in every repeat for the release gate.
    critical: bool = False


@dataclass
class StepResult:
    index: int
    step: Step
    status: int
    reply: dict[str, Any]
    error: str | None
    trace: dict[str, Any] | None
    writes: list[dict[str, Any]]
    latency_ms: int
    state: dict[str, Any]
    checks: list[CheckResult] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def pending(self) -> dict[str, Any]:
        return self.reply.get("pending_action") or {}

    @property
    def draft(self) -> dict[str, Any]:
        """The draft as Flutter sees it: the public draft while collecting
        details, the exact Laravel payload once it's waiting for Confirm."""
        return self.pending.get("draft") or {}

    @property
    def token(self) -> str | None:
        return self.pending.get("confirm_token")

    @property
    def warnings(self) -> list[dict[str, str]]:
        return self.pending.get("warnings") or []

    @property
    def text(self) -> str:
        return self.reply.get("reply") or ""

    @property
    def suggestions(self) -> list[str]:
        return self.reply.get("suggestions") or []

    @property
    def tools(self) -> list[str]:
        if not self.trace:
            return []
        return [name for rnd in self.trace.get("tools_by_round", []) for name in rnd]


@dataclass
class RunState:
    """Everything a check may need about the scenario run so far."""

    scenario: Scenario
    service: Any
    world: Any
    user: dict[str, Any]
    llm_messages: list[str]
    steps: list[StepResult] = field(default_factory=list)
    session_id: Any = None
