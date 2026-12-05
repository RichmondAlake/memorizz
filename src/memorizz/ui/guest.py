"""A guest who may use one agent's playground and nothing else.

A UI extension can sign a browser in as a guest (the Simuground does it with
a workshop key). The guest sees the real playground for that one agent: the
chat, its conversations and the inspector. Everything that changes the agent,
runs on the host's machine or reads anything outside that agent stays off,
with the scope's note on why.

The middleware asks :func:`allows` before every request a guest sends, and
routes that take a conversation id from the request check it with
:func:`check_memory_id`. The agent always comes from the scope, never from
the request.
"""

from __future__ import annotations

import re
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, List, Optional, Sequence

from fastapi import HTTPException


@dataclass(frozen=True)
class GuestScope:
    """One signed-in guest and the agent they may use."""

    agent_id: str
    #: Who the guest is, for the activity log ("workshop:Ada's key").
    actor: str = "guest"
    #: Shown beside the store chip, e.g. "Workshop".
    label: str = "Guest"
    #: The note on every control that is off.
    tooltip: str = "Not available to guests."
    #: Where "Sign out" goes (a GET that clears the sign-in).
    exit_href: str = ""
    #: Other pages the guest may open, by exact path.
    pages: Sequence[str] = ()
    #: Conversations the guest may read and continue but not delete.
    protected_memory_ids: Sequence[str] = ()
    #: Called before each model call the guest asks for (a chat turn, a
    #: compaction). Returns why it is refused, e.g. a rate limit, or None.
    before_turn: Optional[Callable[[], Optional[str]]] = field(
        default=None, compare=False
    )

    @property
    def home(self) -> str:
        return f"/agents/{self.agent_id}/playground"


current_guest: ContextVar[Optional[GuestScope]] = ContextVar(
    "memorizz_ui_guest", default=None
)


def guest() -> Optional[GuestScope]:
    """The guest this request is for, or None for the host."""
    return current_guest.get()


#: Form fields a guest may not use to change how a chat turn runs (another
#: model, instruction or end user, or a harness on the host's machine). The
#: page sends the agent's own model and instruction with every message;
#: those, unchanged, are fine.
GUEST_REFUSED_TURN_FIELDS = (
    "llm_model",
    "instruction",
    "user_id",
    "harness_grant",
    "harness_workspace",
    "answer_harness",
    "answer_model",
)


def _routes(agent: str) -> List[tuple]:
    """(methods, path pattern, query parameter that must name the agent)."""
    a = re.escape(agent)
    read = {"GET", "HEAD"}
    routes = [
        (read, rf"/agents/{a}/playground"),
        (read, rf"/agents/{a}/playground/thread"),
        (read, rf"/agents/{a}/playground/context-history(?:/[^/]+)?"),
        (read, rf"/api/agents/{a}/playground/traces"),
        (read, rf"/api/agents/{a}/live"),
        (read, rf"/api/agents/{a}/skills"),
        (read, rf"/api/agents/{a}/knowledge-base"),
        (read, rf"/api/agents/{a}/prospection"),
        (read, rf"/api/agents/{a}/prospection/(?:metrics|capabilities|prospects)"),
        (read, rf"/api/agents/{a}/automation-runs"),
        # The sidebar's status line; the route keeps it to this agent.
        (read, r"/api/nav/agent-status"),
        ({"POST"}, rf"/agents/{a}/playground/stream"),
        ({"POST"}, rf"/agents/{a}/playground/compact"),
        # A live voice call inside one of its conversations, and hanging up
        # (the routes hold guests to the call limits and their own calls).
        ({"POST"}, rf"/api/agents/{a}/voice/session"),
        ({"DELETE"}, rf"/api/agents/{a}/voice/session/[^/]+"),
        # Rename or delete one of its own conversations (the routes check
        # that the conversation is this agent's).
        ({"POST", "DELETE"}, rf"/api/agents/{a}/threads/[^/]+"),
    ]
    # Usage and memory changes, for this agent only.
    agent_reads = [
        r"/traces/usage\.json",
        r"/traces/memory-history",
        r"/traces/memory-history/[^/]+/record",
    ]
    return [(m, p, None) for m, p in routes] + [
        (read, pattern, "agent_id") for pattern in agent_reads
    ]


def allows(
    scope: GuestScope, method: str, path: str, query: Optional[Any] = None
) -> bool:
    """Whether a guest may send this request at all. ``query`` is the
    request's query parameters (a mapping)."""
    method = method.upper()
    if method == "OPTIONS":
        return True
    if path in tuple(scope.pages or ()) and method in {"GET", "HEAD"}:
        return True
    for methods, pattern, must_name in _routes(scope.agent_id):
        if method not in methods or not re.fullmatch(pattern, path):
            continue
        if must_name is None:
            return True
        values = (
            query.getlist(must_name)
            if hasattr(query, "getlist")
            else ([query.get(must_name)] if query and query.get(must_name) else [])
        )
        return values == [scope.agent_id]
    return False


def allowed_writes(scope: GuestScope) -> List[str]:
    """The writes the page may send, for its read-only guard: exact paths,
    and prefixes ending in ``*``."""
    agent = scope.agent_id
    return [
        f"/agents/{agent}/playground/stream",
        f"/agents/{agent}/playground/compact",
        f"/api/agents/{agent}/voice/session",
        f"/api/agents/{agent}/voice/session/*",
        f"/api/agents/{agent}/threads/*",
    ]


def check_memory_id(
    agent: Any,
    memory_id: Optional[str],
    *,
    new_ok: bool = False,
    exists: Optional[Callable[[str], bool]] = None,
) -> None:
    """Refuse a guest a conversation that is not their agent's.

    A conversation the agent already has is fine. With ``new_ok`` a fresh
    one is too: a random UUID that no conversation in the store uses yet
    (``exists`` says whether one does), so a guest can never write into
    another agent's conversation by naming it. Does nothing for the host.
    """
    if guest() is None or not memory_id:
        return
    owned = set(getattr(agent, "memory_ids", None) or [])
    if memory_id in owned:
        return
    if new_ok:
        try:
            fresh = str(uuid.UUID(memory_id)) == memory_id.lower()
        except (ValueError, AttributeError, TypeError):
            fresh = False
        if fresh and not (exists and exists(memory_id)):
            return
    raise HTTPException(status_code=404, detail="Conversation not found")


def _same(value: Any) -> str:
    return str(value or "").replace("\r\n", "\n").strip()


def refuse_turn_fields(form: Any, agent: Any = None) -> None:
    """Refuse a guest's chat turn that asks to run differently from how the
    agent was saved. Its own model and instruction, sent back unchanged, are
    not a change."""
    scope = guest()
    if scope is None:
        return
    llm = getattr(agent, "llm_config", None) or {}
    saved = {
        "llm_model": _same(llm.get("model") or llm.get("deployment_name")),
        "instruction": _same(getattr(agent, "instruction", "")),
    }
    for name in GUEST_REFUSED_TURN_FIELDS:
        value = _same(form.get(name))
        if value and value != saved.get(name):
            raise HTTPException(status_code=403, detail=scope.tooltip)


def before_turn() -> None:
    """Ask the scope whether a guest may make another model call now."""
    scope = guest()
    if scope is None or scope.before_turn is None:
        return
    refused = scope.before_turn()
    if refused:
        raise HTTPException(status_code=429, detail=refused)


def keep_to_scope(agent_ids: Iterable[str]) -> List[str]:
    """Of these agent ids, the ones the current request may see."""
    scope = guest()
    ids = list(agent_ids)
    if scope is None:
        return ids
    return [agent_id for agent_id in ids if agent_id == scope.agent_id]


__all__ = [
    "GUEST_REFUSED_TURN_FIELDS",
    "GuestScope",
    "allowed_writes",
    "allows",
    "before_turn",
    "check_memory_id",
    "current_guest",
    "guest",
    "keep_to_scope",
    "refuse_turn_fields",
]
