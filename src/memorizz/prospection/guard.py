# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Reversibility guards and deterministic risk-tier calculation for prospection.

Risk tiers are ALWAYS computed deterministically from declared tool policies
(``@governed_tool``, MCP tool annotations) and external taint — NEVER from an
LLM's self-reported classification:

* **Tier 0** (read-only prep / internal memory domain): declared read-only
  (``side_effects=False``, ``requires_approval=False``) or internal memory tool.
  Background process may run it when ``auto_run_max_risk_tier >= 0``.
* **Tier 1** (reversible internal change / undeclared callable): declared
  ``side_effects=True, requires_approval=False``, or a plain callable that
  declares no policy. Pauses under ``CAREFUL``; runs under ``OPEN`` when
  ``auto_run_max_risk_tier >= 1``.
* **Tier 2** (outbound / destructive / approval-required / externally tainted):
  ``requires_approval=True`` OR derived from external content without
  ``allow_external_actions=True``. ALWAYS requires user confirmation.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple

CAREFUL = "careful"
OPEN = "open"

#: Domains of tools that only change what the agent itself remembers.
INTERNAL_DOMAINS = frozenset({"memory"})

_active: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "memorizz_prospection_guard", default=None
)

_in_prospection: ContextVar[bool] = ContextVar(
    "memorizz_prospection_pass_active", default=False
)


def active_guard() -> Optional[Dict[str, Any]]:
    """The execution guard of the prospection action running in this context."""
    return _active.get()


def prospection_active() -> bool:
    """True while inside a prospection recombiner pass or autonomous action."""
    return bool(_in_prospection.get())


@contextmanager
def prospection_pass() -> Iterator[None]:
    """Mark the enclosed block as internal prospection work (no recursive ticks/pulls)."""
    token = _in_prospection.set(True)
    try:
        yield
    finally:
        _in_prospection.reset(token)


@contextmanager
def acting(mode: str, reason: str = "") -> Iterator[None]:
    """Run the enclosed agent turn under a prospection reversibility guard."""
    if mode not in (CAREFUL, OPEN):
        raise ValueError("A prospection guard is 'careful' or 'open'")
    token = _active.set({"mode": mode, "reason": str(reason or "")})
    try:
        yield
    finally:
        _active.reset(token)


def guarded_policy(
    tool_name: str, policy: Dict[str, Any], *, declared: bool = True
) -> Dict[str, Any]:
    """Effective approval policy for ``tool_name`` under the active guard.

    Outside a guarded prospection step, ``policy`` is returned unchanged.
    Under ``CAREFUL``, any side-effecting tool or any tool that declares no
    policy is escalated to ``requires_approval=True`` (except internal memory
    domain tools).
    """
    guard = _active.get()
    if not guard or guard.get("mode") != CAREFUL:
        return policy
    if policy.get("requires_approval"):
        return policy
    domains = {str(item) for item in policy.get("domains") or ()}
    if domains & INTERNAL_DOMAINS:
        return policy
    if policy.get("side_effects") or not declared:
        why = (
            "it changes something"
            if policy.get("side_effects")
            else "it does not say whether it changes anything"
        )
        return {
            **policy,
            "requires_approval": True,
            "approval_reason": (
                f"The prospection loop chose this step itself, and {tool_name} "
                f"waits for you because {why}."
                + (f" {guard['reason']}" if guard.get("reason") else "")
            ),
        }
    return policy


def tool_risk_tier(agent: Any, tool_name: str) -> Tuple[int, bool, str]:
    """Compute the deterministic risk tier ``(tier, declared, reason)`` for a tool.

    Tier 0: declared read-only or internal ``memory`` domain, no approval needed.
    Tier 1: declared side-effect without approval, or undeclared Python callable.
    Tier 2: ``requires_approval=True`` (outbound / destructive / explicit gate).
    """
    name = str(tool_name or "").strip()
    if not name:
        return 0, True, "no tool required"
    if name == "mcp_call_tool":
        return 2, False, "generic MCP dispatcher requires user confirmation"

    declared = False
    try:
        if agent._mcp_call_target(name, {}) is not None:
            declared = True
    except Exception:
        pass
    if not declared:
        try:
            declared = bool(agent._tool_declares_policy(name))
        except Exception:
            declared = False

    try:
        policy = dict(agent._effective_tool_policy(name, {}) or {})
    except Exception:
        return 2, False, "tool policy could not be evaluated"

    if policy.get("requires_approval"):
        return 2, declared, "tool requires explicit approval"

    domains = {str(item) for item in policy.get("domains") or ()}
    if domains & INTERNAL_DOMAINS:
        return 0, True, "internal memory tool"

    if declared and not policy.get("side_effects"):
        return 0, True, "declared read-only tool"

    if declared and policy.get("side_effects"):
        return 1, True, "declared side-effecting tool"

    return 1, False, "undeclared tool treated as reversible internal write"


def action_risk_tier(
    agent: Any,
    tools: Sequence[str],
    *,
    external: bool = False,
    allow_external_actions: bool = False,
) -> Tuple[int, str]:
    """Compute the deterministic risk tier for a proposed action."""
    if external and not allow_external_actions:
        return (
            2,
            "Derived from external source content; requires user confirmation.",
        )

    clean_tools = [str(t).strip() for t in (tools or ()) if str(t).strip()]
    if not clean_tools:
        return 0, "Read-only synthesis or preparation (no external side effects)."

    highest = 0
    reason = "Read-only tool preparation."
    for name in clean_tools:
        tier, _declared, why = tool_risk_tier(agent, name)
        if tier > highest:
            highest = tier
            reason = f"{name}: {why}."
    return highest, reason
