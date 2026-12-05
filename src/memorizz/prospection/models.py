# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""First-class data models for the MemoRizz prospection loop.

A :class:`Prospect` is a dedicated memory unit persisted under
``MemoryType.PROSPECTS``. It holds a predicted upcoming situation, a proposed
action grounded in the agent's real tools/workflows, mandatory links to the
source memories it was simulated from, a deterministic risk tier, a ranking
score, an expiry timestamp, and an outcome trace.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

#: Seed categories in default drive-priority order.
SEED_KINDS = (
    "commitment",
    "deadline",
    "pattern",
    "failure",
    "important",
    "source",
    "activity",
)

#: Default drive weights per seed kind (tunable per agent and adapted by outcomes).
DEFAULT_SEED_WEIGHTS: Dict[str, float] = {
    "commitment": 1.0,
    "deadline": 0.95,
    "activity": 0.90,
    "failure": 0.85,
    "source": 0.85,
    "important": 0.80,
    "pattern": 0.75,
}

#: Status lifecycle of a prospect memory unit.
PROSPECT_STATUSES = (
    "proposed",
    "accepted",
    "running",
    "executed",
    "awaiting_approval",
    "failed",
    "rejected",
    "deferred",
    "expired",
    "stale",
    "shadow",
)

#: Statuses eligible for deduplication refresh or surfacing.
LIVE_STATUSES = frozenset({"proposed", "deferred"})

#: Outcome labels recorded after a prospect is resolved.
OUTCOMES = (
    "useful",
    "not_useful",
    "situation_did_not_occur",
)

#: Risk tier descriptions keyed by deterministic tier number.
RISK_TIER_LABELS: Dict[int, str] = {
    0: "Tier 0 · Read-only prep",
    1: "Tier 1 · Reversible internal",
    2: "Tier 2 · User confirmation",
}


@dataclass
class ProspectSeed:
    """The stored memory or signal that initiated a prospection pass."""

    memory_id: str
    kind: str = "commitment"
    summary: str = ""
    memory_type: str = ""
    timestamp: Optional[str] = None
    due_at: Optional[str] = None
    priority: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "kind": self.kind,
            "summary": self.summary,
            "memory_type": self.memory_type,
            "timestamp": self.timestamp,
            "due_at": self.due_at,
            "priority": round(float(self.priority), 4),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ProspectSeed":
        raw = data if isinstance(data, dict) else {}
        return cls(
            memory_id=str(raw.get("memory_id") or ""),
            kind=str(raw.get("kind") or "commitment"),
            summary=str(raw.get("summary") or ""),
            memory_type=str(raw.get("memory_type") or ""),
            timestamp=raw.get("timestamp"),
            due_at=raw.get("due_at"),
            priority=float(raw.get("priority", 0.5) or 0.5),
        )


@dataclass
class ProposedAction:
    """Action proposed by a prospection pass, grounded in real capabilities."""

    description: str
    tool_or_workflow: Optional[str] = None
    tools: List[str] = field(default_factory=list)
    workflow_id: Optional[str] = None
    risk_tier: int = 1
    estimated_tokens: int = 600
    estimated_tool_calls: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "description": self.description,
            "tool_or_workflow": self.tool_or_workflow,
            "tools": list(self.tools or []),
            "workflow_id": self.workflow_id,
            "risk_tier": int(self.risk_tier),
            "estimated_tokens": int(self.estimated_tokens),
            "estimated_tool_calls": int(self.estimated_tool_calls),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ProposedAction":
        raw = data if isinstance(data, dict) else {}
        tools = raw.get("tools")
        return cls(
            description=str(raw.get("description") or ""),
            tool_or_workflow=raw.get("tool_or_workflow"),
            tools=[str(t) for t in (tools or []) if str(t).strip()]
            if isinstance(tools, (list, tuple))
            else [],
            workflow_id=raw.get("workflow_id"),
            risk_tier=int(
                raw.get("risk_tier", 1) if raw.get("risk_tier") is not None else 1
            ),
            estimated_tokens=int(raw.get("estimated_tokens") or 600),
            estimated_tool_calls=int(raw.get("estimated_tool_calls") or 1),
        )


@dataclass
class Prospect:
    """A first-class prospect memory unit stored in ``MemoryType.PROSPECTS``."""

    prospect_id: str
    agent_id: str
    created_at: str
    predicted_situation: str
    proposed_action: Dict[str, Any]
    source_memory_ids: List[str] = field(default_factory=list)
    seed: Dict[str, Any] = field(default_factory=dict)
    title: str = ""
    message: str = ""
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.5
    score: float = 0.0
    risk_tier: int = 1
    status: str = "proposed"
    outcome: Optional[str] = None
    decision: str = "ask"
    reason: str = ""
    by: Optional[str] = None
    origin: str = "grounded"
    routine: str = ""
    external: bool = False
    dedup_key: str = ""
    memory_id: Optional[str] = None
    thread_id: Optional[str] = None
    user_id: Optional[str] = None
    proposal_id: Optional[str] = None
    result: Optional[str] = None
    error: Optional[str] = None
    trigger: str = "event"
    about: Dict[str, Any] = field(default_factory=dict)
    expires_at: Optional[str] = None
    updated_at: Optional[str] = None
    refreshed_count: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.seed, ProspectSeed):
            self.seed = self.seed.to_dict()
        elif not isinstance(self.seed, dict):
            self.seed = {}
        if isinstance(self.proposed_action, ProposedAction):
            self.proposed_action = self.proposed_action.to_dict()
        elif not isinstance(self.proposed_action, dict):
            self.proposed_action = {"description": str(self.proposed_action or "")}
        if (
            "risk_tier" in self.proposed_action
            and self.proposed_action["risk_tier"] is not None
        ):
            self.risk_tier = int(self.proposed_action["risk_tier"])
        else:
            self.proposed_action["risk_tier"] = int(self.risk_tier)
        self.source_memory_ids = [
            str(item).strip()
            for item in (self.source_memory_ids or [])
            if str(item).strip()
        ]
        if not self.title:
            self.title = (self.predicted_situation or self.prompt)[:80]
        if not self.message:
            self.message = self.predicted_situation or self.prompt

    @property
    def id(self) -> str:
        """Alias for ``prospect_id``."""
        return self.prospect_id

    @property
    def prompt(self) -> str:
        """Actionable follow-up prompt derived from ``proposed_action``."""
        return str(
            (self.proposed_action or {}).get("description") or self.message or ""
        )

    @property
    def risk_label(self) -> str:
        return RISK_TIER_LABELS.get(int(self.risk_tier), f"Tier {self.risk_tier}")

    def to_dict(self) -> Dict[str, Any]:
        action = dict(self.proposed_action or {})
        action["risk_tier"] = int(self.risk_tier)
        return {
            "record_type": "prospect",
            "memory_type": "prospects",
            "prospect_id": self.prospect_id,
            "id": self.prospect_id,
            "agent_id": self.agent_id,
            "memory_id": self.memory_id,
            "thread_id": self.thread_id,
            "user_id": self.user_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at or self.created_at,
            "expires_at": self.expires_at,
            "seed": dict(self.seed or {}),
            "predicted_situation": self.predicted_situation,
            "title": self.title,
            "message": self.message,
            "prompt": self.prompt,
            "proposed_action": action,
            "source_memory_ids": list(self.source_memory_ids),
            "evidence": list(self.evidence or []),
            "confidence": round(float(self.confidence), 4),
            "score": round(float(self.score), 4),
            "risk_tier": int(self.risk_tier),
            "risk_label": self.risk_label,
            "status": self.status,
            "outcome": self.outcome,
            "decision": self.decision,
            "reason": self.reason,
            "by": self.by,
            "origin": self.origin,
            "routine": self.routine,
            "external": bool(self.external),
            "dedup_key": self.dedup_key,
            "proposal_id": self.proposal_id,
            "result": self.result,
            "error": self.error,
            "trigger": self.trigger,
            "about": dict(self.about or {}),
            "refreshed_count": int(self.refreshed_count or 0),
        }

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "Prospect":
        data = dict(row or {})
        prospect_id = str(
            data.get("prospect_id") or data.get("id") or data.get("_id") or ""
        )
        proposed_action = data.get("proposed_action")
        if not isinstance(proposed_action, dict):
            proposed_action = {
                "description": str(data.get("prompt") or data.get("message") or ""),
                "risk_tier": int(data.get("risk_tier", 1) or 1),
            }
        predicted_situation = str(
            data.get("predicted_situation")
            or data.get("message")
            or data.get("title")
            or ""
        )
        risk_tier = data.get("risk_tier")
        if risk_tier is None:
            risk_tier = proposed_action.get("risk_tier", 1)
        return cls(
            prospect_id=prospect_id,
            agent_id=str(data.get("agent_id") or ""),
            created_at=str(data.get("created_at") or ""),
            expires_at=data.get("expires_at"),
            updated_at=data.get("updated_at"),
            seed=dict(data.get("seed") or {})
            if isinstance(data.get("seed"), dict)
            else {},
            predicted_situation=predicted_situation,
            title=str(data.get("title") or ""),
            message=str(data.get("message") or ""),
            proposed_action=dict(proposed_action),
            source_memory_ids=list(data.get("source_memory_ids") or []),
            evidence=list(data.get("evidence") or []),
            confidence=float(
                data.get("confidence", 0.5)
                if data.get("confidence") is not None
                else 0.5
            ),
            score=float(
                data.get("score", 0.0) if data.get("score") is not None else 0.0
            ),
            risk_tier=int(risk_tier if risk_tier is not None else 1),
            status=str(data.get("status") or "proposed"),
            outcome=data.get("outcome"),
            decision=str(data.get("decision") or "ask"),
            reason=str(data.get("reason") or ""),
            by=data.get("by"),
            origin=str(data.get("origin") or "grounded"),
            routine=str(data.get("routine") or ""),
            external=bool(data.get("external", False)),
            dedup_key=str(data.get("dedup_key") or ""),
            memory_id=data.get("memory_id"),
            thread_id=data.get("thread_id"),
            user_id=data.get("user_id"),
            proposal_id=data.get("proposal_id"),
            result=data.get("result"),
            error=data.get("error"),
            trigger=str(data.get("trigger") or "event"),
            about=dict(data.get("about") or {})
            if isinstance(data.get("about"), dict)
            else {},
            refreshed_count=int(data.get("refreshed_count") or 0),
        )

    @classmethod
    def from_event(cls, event: Dict[str, Any]) -> "Prospect":
        """Backwards-compatible alias for :meth:`from_dict`."""
        return cls.from_dict(event)

    def to_context_block(self) -> str:
        """Render as a clearly labeled suggestion for main-thread context."""
        action = self.proposed_action or {}
        tool_ref = (
            action.get("tool_or_workflow")
            or ", ".join(action.get("tools") or [])
            or "response"
        )
        sources = ", ".join(self.source_memory_ids[:5])
        return (
            f"- Prospect [{self.prospect_id}] (score={self.score:.2f}, "
            f"confidence={self.confidence:.2f}, {self.risk_label}):\n"
            f"  Predicted situation: {self.predicted_situation}\n"
            f"  Proposed action ({tool_ref}): {self.prompt}\n"
            f"  Sources: {sources}"
        )

    def __str__(self) -> str:
        label = {
            "executed": "Executed" if self.by == "agent" else "Carried out",
            "awaiting_approval": "Waiting for approval",
            "failed": "Failed",
            "rejected": "Rejected",
            "deferred": "Deferred",
            "expired": "Expired",
            "stale": "Stale",
            "shadow": "Shadow prospect",
        }.get(self.status, "Prospect")
        return f"{label}: {self.title} - {self.message}"
