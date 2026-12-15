"""Small operator surface for learning events, compilation, and forgetting."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from ...learning import LearningControlPlane
from ...learning.compiler import MemoryCompiler
from ..control_plane_monitor import build_control_plane_view
from ..dashboard import template_helpers
from ..helpers import (
    _agent_field,
    _build_agent_nav_items,
    _extract_agent_identifier,
    _extract_agent_persona_name,
    _list_agents,
)
from ..security import ui_read_only
from ..state import _state, templates

logger = logging.getLogger(__name__)
router = APIRouter(tags=["learning-control-plane"])
_last_actions: Dict[str, Dict[str, Any]] = {}


def _plane(agent_id: str) -> LearningControlPlane:
    return LearningControlPlane(
        _state["provider"],
        agent_id=agent_id,
        config={"enabled": True, "compile_async": False},
    )


def _retention_overrides(agent_id: str) -> Optional[Dict[str, Any]]:
    """The agent's per-agent ``retrieval_policy["retention"]`` mapping, if any."""
    try:
        agent = _state["provider"].retrieve_memagent(agent_id)
    except Exception:
        return None
    policy = getattr(agent, "retrieval_policy", None)
    if hasattr(policy, "to_dict"):
        policy = policy.to_dict()
    if isinstance(policy, dict) and isinstance(policy.get("retention"), dict):
        return dict(policy["retention"])
    return None


def _saved_agent(agent_id: str) -> Any:
    try:
        return _state["provider"].retrieve_memagent(agent_id)
    except Exception:
        return None


def _manager_config(record: Any, path: str) -> Any:
    """The memory manager a saved agent uses for ``"turns"`` or
    ``"consolidation"`` (a MemoryManagerConfig), or None."""
    from ...memory_manager import resolve

    feature = "memory_routing" if path == "turns" else "memory_consolidation"
    setting = (_agent_field(record, feature) or {}).get("manager")
    try:
        return resolve(setting, resolve(_agent_field(record, "memory_manager") or None))
    except (TypeError, ValueError):
        return None


def _record_manager(record: Any, path: str) -> Any:
    """That manager, ready to answer; None when the agent has none or it
    cannot run here (the background model then does the work)."""
    from ...memory_manager import manager_for

    config = _manager_config(record, path)
    if config is None:
        return None
    try:
        manager = manager_for(config, _state["provider"])
        return None if manager.problem else manager
    except Exception as exc:
        logger.warning("The memory manager is not available: %s", exc)
        return None


def _manager_panel(agent_id: str, record: Any) -> Dict[str, Any]:
    """The Memory manager panel: which model, its open questions and its
    latest calls."""
    from ...memory_manager import ManagerLog, manager_for

    turns = _manager_config(record, "turns")
    upkeep = _manager_config(record, "consolidation")
    log = ManagerLog(_state["provider"])
    questions = log.questions(agent_id)
    calls = log.calls(agent_id, limit=6)
    config = turns or upkeep
    if config is None and not questions and not calls:
        return {}
    problem = None
    label = None
    if config is not None:
        label = config.label
        try:
            # Resolving finds the folder; the model itself is not loaded.
            manager = manager_for(config, _state["provider"])
            label, problem = manager.label, manager.problem
        except Exception as exc:
            problem = str(exc)
    return {
        "label": label,
        "problem": problem,
        "turns": turns is not None,
        "consolidation": upkeep is not None,
        "questions": questions,
        "calls": [
            {
                "call_id": call.get("call_id"),
                "task": call.get("task"),
                "created_at": call.get("created_at"),
                "said": call.get("user") or "",
                "valid": bool(call.get("valid")),
                "corrected": bool(call.get("correction")),
                "operations": call.get("operations") or [],
            }
            for call in calls
        ],
    }


def _consolidator(agent_id: str, *, with_model: bool = True) -> Any:
    """A consolidator for a saved agent, on its background (else chat) model."""
    from ...learning.consolidation import (
        ConsolidationConfig,
        MemoryConsolidator,
        model_for_agent,
    )

    record = _saved_agent(agent_id)
    model = None
    if with_model and record is not None:
        try:
            model = model_for_agent(record)
        except Exception as exc:
            logger.warning("No consolidation model for %s: %s", agent_id, exc)
    try:
        config = ConsolidationConfig.from_value(
            _agent_field(record, "memory_consolidation") or None
        )
    except (TypeError, ValueError):
        config = ConsolidationConfig()
    return MemoryConsolidator(
        _state["provider"],
        agent_id=agent_id,
        model=model,
        config=config,
        knowledge_base_ids=_agent_field(record, "knowledge_base_ids") or (),
        decision_model=_agent_field(record, "decision_model") or None,
        manager=_record_manager(record, "consolidation") if with_model else None,
        entity_policy=_agent_field(record, "entity_policy") or None,
        manager_reads_turns=_manager_config(record, "turns") is not None,
    )


def _persona_learner(agent_id: str, *, with_model: bool = True) -> Any:
    """A persona learner for a saved agent, on its background (else chat) model."""
    from ...learning.consolidation import model_for_agent
    from ...learning.persona_learning import PersonaLearner, PersonaLearningConfig

    record = _saved_agent(agent_id)
    model = None
    if with_model and record is not None:
        try:
            model = model_for_agent(record)
        except Exception as exc:
            logger.warning("No persona review model for %s: %s", agent_id, exc)
    try:
        config = PersonaLearningConfig.from_value(
            _agent_field(record, "persona_learning") or None
        )
    except (TypeError, ValueError):
        config = PersonaLearningConfig()
    return PersonaLearner(
        _state["provider"],
        agent_id,
        model=model,
        config=config,
        multi_tenant=bool(_agent_field(record, "multi_tenant")),
        entities=_entity_scope(agent_id) == "memory",
    )


def _entity_scope(agent_id: str) -> str:
    policy = _agent_field(_saved_agent(agent_id), "retrieval_policy")
    if hasattr(policy, "to_dict"):
        policy = policy.to_dict()
    return str((policy or {}).get("entity_scope") or "memory")


def _refine_cycle(agent_id: str) -> Any:
    """A refine cycle handle for reading an agent's stored runs. It needs only
    the provider and the agent's ID, so no model is loaded."""
    from types import SimpleNamespace

    from ...learning.refine import RefineCycle

    return RefineCycle(
        SimpleNamespace(memory_provider=_state["provider"], agent_id=agent_id)
    )


def _pending_consolidations(agent_id: str) -> Dict[str, Any]:
    """Plans left for review: those the background schedule made in this
    process, and those a refine cycle stored with its run (which outlive a
    restart)."""
    from ...learning.consolidation import ConsolidationPlan
    from ...memagent.core import _shared_upkeep

    plans = dict(_shared_upkeep(_state["provider"], agent_id).plans)
    try:
        for item in _refine_cycle(agent_id).pending_plans():
            if item.get("kind") == "consolidation" and item.get("plan"):
                plans.setdefault(
                    str(item["plan_id"]), ConsolidationPlan.from_dict(item["plan"])
                )
    except Exception as exc:
        logger.debug("Stored refine plans unavailable: %s", exc)
    return plans


def _forget_pending_consolidation(agent_id: str, plan_id: str) -> None:
    """Drop a reviewed plan from the process and from its refine run."""
    from ...memagent.core import _shared_upkeep

    _shared_upkeep(_state["provider"], agent_id).plans.pop(plan_id, None)
    try:
        cycle = _refine_cycle(agent_id)
        for item in cycle.pending_plans():
            if str(item.get("plan_id")) == str(plan_id):
                cycle.resolve_pending(item["run_id"], plan_id)
    except Exception as exc:
        logger.debug("Refine run pending list not updated: %s", exc)


def _refine_panel(agent_id: str, schedule: Any) -> Dict[str, Any]:
    """The Refine cycles section: whether upkeep runs as a cycle, the runs so
    far and what they left waiting."""
    settings = schedule if isinstance(schedule, dict) else {}
    panel: Dict[str, Any] = {
        "enabled": bool(settings.get("refine_cycle")),
        "interval_hours": settings.get("refine_interval_hours") or 24,
        "runs": [],
        "waiting": 0,
        "scheduled": False,
        "next_run_at": None,
    }
    try:
        cycle = _refine_cycle(agent_id)
        panel["runs"] = cycle.list_runs(limit=8)
        panel["waiting"] = len(cycle.pending_plans())
    except Exception as exc:
        logger.debug("Refine runs unavailable: %s", exc)
    try:
        from ..app import _get_automation_store_for_ui

        store = _get_automation_store_for_ui()
        for job in store.list_jobs(agent_id=agent_id, enabled=None) if store else []:
            if job.action_type == "refine_cycle":
                panel["scheduled"] = bool(job.enabled)
                panel["next_run_at"] = job.next_run_at
                panel["job_id"] = job.job_id
    except Exception as exc:
        logger.debug("Refine schedule unavailable: %s", exc)
    return panel


def _applied_consolidations(agent_id: str, limit: int = 8) -> list:
    """Recently applied consolidation plans, from the memory history journal."""
    from ...memory_history import MemoryHistory

    try:
        events = MemoryHistory(_state["provider"]).timeline(
            agent_id=agent_id, limit=1000
        )["events"]
    except Exception as exc:
        logger.debug("Consolidation history unavailable: %s", exc)
        return []
    plans: Dict[str, Dict[str, Any]] = {}
    for event in events:
        source = str(event.get("source") or "")
        if not source.startswith("consolidation:"):
            continue
        parts = source.split(":")
        plan = plans.setdefault(
            parts[1],
            {
                "plan_id": parts[1],
                "changes": 0,
                "undone": False,
                "approver": event.get("actor"),
                "at": event.get("timestamp"),
                "memory_id": event.get("memory_id"),
                "user_id": event.get("user_id"),
            },
        )
        if source.endswith(":restore"):
            plan["undone"] = True
        else:
            plan["changes"] += 1
            plan["at"] = max(str(plan["at"] or ""), str(event.get("timestamp") or ""))
            plan["memory_id"] = plan["memory_id"] or event.get("memory_id")
    return sorted(plans.values(), key=lambda item: str(item["at"]), reverse=True)[
        :limit
    ]


def _redirect(agent_id: str, **scope: Any) -> RedirectResponse:
    query = {"agent_id": agent_id}
    query.update(
        {key: value for key, value in scope.items() if value not in (None, "")}
    )
    return RedirectResponse(
        url="/learning-control-plane?" + urlencode(query), status_code=303
    )


def _capture_enabled(agent: Any) -> Optional[bool]:
    """Whether the saved agent records learning events (None: not a saved agent).

    Agents persist the effective setting, including the control plane that
    continual learning turns on implicitly.
    """
    if agent is None:
        return None
    return bool(_agent_field(agent, "learning_control_plane"))


@router.get("/learning-control-plane", response_class=HTMLResponse)
def learning_control_plane_page(
    request: Request,
    agent_id: Optional[str] = None,
    memory_id: Optional[str] = None,
    user_id: Optional[str] = None,
    thread_id: Optional[str] = None,
):
    if not _state["provider"]:
        return RedirectResponse(url="/connect", status_code=302)
    try:
        agents = _list_agents() or []
    except Exception:
        agents = []
    by_id = {
        identifier: agent
        for agent in agents
        for identifier in [_extract_agent_identifier(agent)]
        if identifier
    }
    known_ids = list(by_id)
    selected = (
        agent_id if agent_id in known_ids else (known_ids[0] if known_ids else agent_id)
    )
    selected_agent = by_id.get(selected or "")
    # The scope form always submits every field; a blank field means "all".
    memory_id, user_id, thread_id = (
        (value or "").strip() for value in (memory_id, user_id, thread_id)
    )
    view = None
    error = None
    if selected:
        plane = _plane(selected)
        try:
            records = plane.store.list_records(
                memory_id=memory_id or None,
                user_id=user_id or ...,
                thread_id=thread_id or None,
                limit=50_000,
            )
            saved = _agent_field(selected_agent, "learning_control_plane_config")
            budget = (
                saved.get("evidence_token_budget") if isinstance(saved, dict) else None
            )
            view = build_control_plane_view(
                records,
                # The stream the compile and dry-run actions work on.
                scope_stream_id=MemoryCompiler.stream_id(
                    selected,
                    memory_id=memory_id or None,
                    user_id=user_id or None,
                    thread_id=thread_id or None,
                ),
                evidence_budget=budget or plane.config.evidence_token_budget,
            )
        except Exception as exc:
            logger.error("Learning control-plane page failed: %s", exc)
            error = str(exc)
        finally:
            plane.close()
    suppressed = []
    if selected:
        review_plane = _plane(selected)
        try:
            suppressed = review_plane.suppressed_memories(
                memory_id=memory_id or None, user_id=user_id if user_id else ...
            )
        except Exception as exc:
            logger.debug("Suppressed-memory listing failed: %s", exc)
        finally:
            review_plane.close()
    consolidation: Dict[str, Any] = {}
    if selected:
        try:
            record = selected_agent or _saved_agent(selected)
            schedule = _agent_field(record, "memory_consolidation") or None
            background = _agent_field(record, "background_llm_config") or {}
            chat = _agent_field(record, "llm_config") or {}
            model = background or chat
            consolidation = {
                "memory_ids": list(_agent_field(record, "memory_ids") or []),
                "schedule": schedule,
                "model": (
                    f"{model.get('provider')}/{model.get('model')}"
                    if model.get("model")
                    else None
                ),
                "model_is_background": bool(background),
                "pending": list(_pending_consolidations(selected).values()),
                "applied": _applied_consolidations(selected),
                "entity_scope": _entity_scope(selected),
            }
        except Exception as exc:
            logger.debug("Consolidation panel data failed: %s", exc)
    persona_learning: Dict[str, Any] = {}
    if selected:
        try:
            persona_learning = _persona_learner(selected, with_model=False).status()
            persona_learning["memory_ids"] = consolidation.get("memory_ids") or []
            persona_learning["model"] = consolidation.get("model")
            persona_learning["model_is_background"] = consolidation.get(
                "model_is_background"
            )
        except Exception as exc:
            logger.debug("Persona learning panel data failed: %s", exc)
    refine: Dict[str, Any] = {}
    if selected:
        refine = _refine_panel(selected, consolidation.get("schedule"))
    manager_panel: Dict[str, Any] = {}
    if selected:
        try:
            manager_panel = _manager_panel(
                selected, selected_agent or _saved_agent(selected)
            )
        except Exception as exc:
            logger.debug("Memory manager panel data failed: %s", exc)
    return templates.TemplateResponse(
        "learning_control_plane.html",
        {
            "refine": refine,
            "manager": manager_panel,
            "suppressed": suppressed,
            "consolidation": consolidation,
            "persona_learning": persona_learning,
            "request": request,
            "provider_type": _state["provider_type"],
            "connection_info": _state["connection_info"],
            "agents_nav": _build_agent_nav_items(
                active_agent_id=selected, agents=agents
            ),
            "agents": agents,
            "known_agent_ids": known_ids,
            "agent_names": {
                identifier: _extract_agent_persona_name(agent)
                for identifier, agent in by_id.items()
            },
            "active_agent_id": selected,
            "selected_agent_id": selected,
            "capture_enabled": _capture_enabled(selected_agent),
            "memory_id": memory_id,
            "user_id": user_id,
            "thread_id": thread_id,
            "view": view,
            "action": _last_actions.get(selected or ""),
            "active_page": "learning-control-plane",
            "ui_read_only": ui_read_only(),
            "error": error,
            "now": datetime.now(timezone.utc),
            **template_helpers(),
        },
    )


@router.post("/learning-control-plane/compile")
async def compile_memory(
    agent_id: str = Form(...),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    plane = _plane(agent_id)
    try:
        report = plane.compile(
            memory_id=memory_id or None,
            user_id=user_id or None,
            thread_id=thread_id or None,
        ).to_dict()
        _last_actions[agent_id] = {
            "kind": "compile",
            "message": f"Compiled {report['compiled_events']} event(s)",
            "report": report,
            "at": datetime.now().isoformat(timespec="seconds"),
        }
    except Exception as exc:
        _last_actions[agent_id] = {"kind": "error", "message": str(exc)}
    finally:
        plane.close()
    return _redirect(
        agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
    )


@router.post("/learning-control-plane/forget-plan")
async def plan_forgetting(
    agent_id: str = Form(...),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    plane = _plane(agent_id)
    try:
        report = plane.plan_forgetting(
            memory_id=memory_id or None,
            user_id=user_id or None,
            thread_id=thread_id or None,
        ).to_dict()
        _last_actions[agent_id] = {
            "kind": "forget-plan",
            "message": f"Dry run found {report['candidate_count']} candidate(s)",
            "report": report,
            "at": datetime.now().isoformat(timespec="seconds"),
        }
    except Exception as exc:
        _last_actions[agent_id] = {"kind": "error", "message": str(exc)}
    finally:
        plane.close()
    return _redirect(
        agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
    )


@router.post("/learning-control-plane/forget-apply")
async def apply_forgetting(
    agent_id: str = Form(...),
    plan_id: str = Form(...),
    approved_by: str = Form(...),
    reason: Optional[str] = Form(None),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    plane = _plane(agent_id)
    try:
        plan = plane.get_forgetting_plan(
            plan_id,
            memory_id=memory_id or None,
            user_id=user_id or None,
            thread_id=thread_id or None,
        )
        scope = {
            "memory_id": memory_id or None,
            "user_id": user_id or None,
            "thread_id": thread_id or None,
        }
        if plane.is_retention_plan(plan):
            report = plane.apply_retention(
                plan,
                approved_by=approved_by,
                reason=reason,
                scope=scope,
                config=_retention_overrides(agent_id),
            ).to_dict()
            message = (
                f"Suppressed {report['tombstoned']} memory record(s); "
                "each can be restored below"
            )
            report["plan_kind"] = "retention"
        else:
            report = plane.apply_forgetting(
                plan, approved_by=approved_by, reason=reason, scope=scope
            ).to_dict()
            message = f"Tombstoned {report['tombstoned']} artifact(s)"
        _last_actions[agent_id] = {
            "kind": "forget-apply",
            "message": message,
            "report": report,
            "at": datetime.now().isoformat(timespec="seconds"),
        }
    except Exception as exc:
        _last_actions[agent_id] = {"kind": "error", "message": str(exc)}
    finally:
        plane.close()
    return _redirect(
        agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
    )


@router.post("/learning-control-plane/retention-plan")
async def plan_retention(
    agent_id: str = Form(...),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    """Dry run over primary memories (conversation, knowledge, entities, ...)."""
    plane = _plane(agent_id)
    try:
        report = plane.plan_retention(
            memory_id=memory_id or None,
            user_id=user_id if user_id else ...,
            thread_id=thread_id or None,
            config=_retention_overrides(agent_id),
        ).to_dict()
        report["plan_kind"] = "retention"
        _last_actions[agent_id] = {
            "kind": "forget-plan",
            "message": (
                f"Dry run found {report['candidate_count']} memory record(s) "
                f"to suppress; {report['retained']} retained"
            ),
            "report": report,
            "at": datetime.now().isoformat(timespec="seconds"),
        }
    except Exception as exc:
        _last_actions[agent_id] = {"kind": "error", "message": str(exc)}
    finally:
        plane.close()
    return _redirect(
        agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
    )


@router.post("/learning-control-plane/unsuppress")
async def unsuppress_memory(
    agent_id: str = Form(...),
    record_id: str = Form(...),
    memory_type: str = Form(...),
    approved_by: str = Form(...),
    reason: Optional[str] = Form(None),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    """Reverse a suppression; the record returns to retrieval immediately."""
    plane = _plane(agent_id)
    try:
        restored = plane.unsuppress_memory(
            record_id, memory_type, approved_by=approved_by, reason=reason
        )
        _last_actions[agent_id] = {
            "kind": "unsuppress",
            "message": (
                f"Restored {record_id[:12]} to retrieval"
                if restored
                else f"{record_id[:12]} was not suppressed"
            ),
            "at": datetime.now().isoformat(timespec="seconds"),
        }
    except Exception as exc:
        _last_actions[agent_id] = {"kind": "error", "message": str(exc)}
    finally:
        plane.close()
    return _redirect(
        agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
    )


def _persona_action(
    agent_id: str,
    memory_id: Optional[str],
    user_id: Optional[str],
    thread_id: Optional[str],
    message: Any,
) -> RedirectResponse:
    """Run one persona action and report it on the page."""
    try:
        _last_actions[agent_id] = {
            "kind": "persona-learning",
            "message": message(),
            "at": datetime.now().isoformat(timespec="seconds"),
        }
    except Exception as exc:
        _last_actions[agent_id] = {"kind": "error", "message": str(exc)}
    return _redirect(
        agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
    )


@router.post("/learning-control-plane/persona-review")
async def review_persona(
    agent_id: str = Form(...),
    persona_memory_id: str = Form(...),
    persona_user_id: Optional[str] = Form(None),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    """Look for a lasting pattern now (the model call takes a while)."""
    from starlette.concurrency import run_in_threadpool

    def _review() -> str:
        review = _persona_learner(agent_id).review(
            persona_memory_id.strip(),
            (persona_user_id or "").strip() or None,
            force=True,
        )
        return review.reason

    try:
        message = await run_in_threadpool(_review)
    except Exception as exc:
        _last_actions[agent_id] = {"kind": "error", "message": str(exc)}
        return _redirect(
            agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
        )
    return _persona_action(agent_id, memory_id, user_id, thread_id, lambda: message)


@router.post("/learning-control-plane/persona-apply")
async def apply_persona(
    agent_id: str = Form(...),
    approved_by: str = Form(...),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    """Apply the change waiting for review."""

    def _apply() -> str:
        _persona, result = _persona_learner(agent_id, with_model=False).apply(
            approved_by
        )
        return f"Persona is now version {result.get('version')}."

    return _persona_action(agent_id, memory_id, user_id, thread_id, _apply)


@router.post("/learning-control-plane/persona-dismiss")
async def dismiss_persona(
    agent_id: str = Form(...),
    approved_by: str = Form(...),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    """Turn down the change waiting for review."""

    def _dismiss() -> str:
        _persona_learner(agent_id, with_model=False).dismiss(approved_by)
        return "Turned down. It won't be proposed again."

    return _persona_action(agent_id, memory_id, user_id, thread_id, _dismiss)


@router.post("/learning-control-plane/persona-undo")
async def undo_persona(
    agent_id: str = Form(...),
    approved_by: str = Form(...),
    version: int = Form(...),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    """Undo one background change."""

    def _undo() -> str:
        _persona, result = _persona_learner(agent_id, with_model=False).undo(
            approved_by, version
        )
        return f"Undone. Persona is now version {result.get('version')}."

    return _persona_action(agent_id, memory_id, user_id, thread_id, _undo)


@router.post("/learning-control-plane/consolidation-plan")
async def plan_consolidation(
    agent_id: str = Form(...),
    consolidation_memory_id: str = Form(...),
    consolidation_user_id: Optional[str] = Form(None),
    consolidation_thread_ids: Optional[str] = Form(None),
    knowledge_base: Optional[str] = Form(None),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    """Dry-run consolidation of one memory (the model calls take a while)."""
    from starlette.concurrency import run_in_threadpool

    target = consolidation_memory_id.strip()
    person = (consolidation_user_id or "").strip() or None
    threads = [
        item.strip()
        for item in (consolidation_thread_ids or "").replace("\n", ",").split(",")
        if item.strip()
    ]

    def _plan() -> Dict[str, Any]:
        consolidator = _consolidator(agent_id)
        wanted = threads or consolidator.recent_threads(target, person)
        plan = consolidator.plan(
            memory_id=target,
            user_id=person,
            thread_ids=wanted,
            knowledge_base=knowledge_base in ("on", "true", "1"),
            entities=_entity_scope(agent_id) == "memory",
        )
        return {**plan.to_dict(), "thread_ids": wanted}

    try:
        report = await run_in_threadpool(_plan)
        total = len(report["ops"])
        _last_actions[agent_id] = {
            "kind": "consolidation-plan",
            "message": (
                f"Consolidation dry run for {target}: {total} change(s) to review"
                if total
                else f"Consolidation dry run for {target}: memory is tidy"
            ),
            "report": report,
            "at": datetime.now().isoformat(timespec="seconds"),
        }
    except Exception as exc:
        _last_actions[agent_id] = {"kind": "error", "message": str(exc)}
    return _redirect(
        agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
    )


@router.post("/learning-control-plane/consolidation-review")
async def review_consolidation(
    agent_id: str = Form(...),
    plan_id: str = Form(...),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    """Open a plan the background schedule left for review."""
    plan = _pending_consolidations(agent_id).get(plan_id)
    if plan is None:
        _last_actions[agent_id] = {
            "kind": "error",
            "message": f"Consolidation plan {plan_id} is no longer waiting",
        }
    else:
        _last_actions[agent_id] = {
            "kind": "consolidation-plan",
            "message": f"Scheduled consolidation plan for {plan.memory_id}",
            "report": plan.to_dict(),
            "at": datetime.now().isoformat(timespec="seconds"),
        }
    return _redirect(
        agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
    )


@router.post("/learning-control-plane/consolidation-apply")
async def apply_consolidation(
    agent_id: str = Form(...),
    plan_id: str = Form(...),
    approved_by: str = Form(...),
    reason: Optional[str] = Form(None),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    """Apply the reviewed plan; every change can be undone."""
    from ...learning.consolidation import ConsolidationPlan

    action = _last_actions.get(agent_id) or {}
    report = (
        action.get("report") if action.get("kind") == "consolidation-plan" else None
    )
    try:
        if not report or report.get("plan_id") != plan_id:
            raise ValueError(
                "This consolidation plan is no longer the one under review; plan again"
            )
        plan = ConsolidationPlan.from_dict(report)
        result = _consolidator(agent_id, with_model=False).apply(
            plan, approved_by=approved_by, reason=reason
        )
        _forget_pending_consolidation(agent_id, plan_id)
        applied = sum(result.applied.values())
        _last_actions[agent_id] = {
            "kind": "consolidation-applied",
            "message": (
                f"Applied {applied} consolidation change(s)"
                + (f"; {len(result.errors)} failed" if result.errors else "")
            ),
            "report": {
                **result.to_dict(),
                "memory_id": plan.memory_id,
                "user_id": plan.user_id,
            },
            "at": datetime.now().isoformat(timespec="seconds"),
        }
    except Exception as exc:
        _last_actions[agent_id] = {"kind": "error", "message": str(exc)}
    return _redirect(
        agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
    )


@router.post("/learning-control-plane/consolidation-restore")
async def restore_consolidation(
    agent_id: str = Form(...),
    plan_id: str = Form(...),
    approved_by: str = Form(...),
    consolidation_memory_id: str = Form(...),
    consolidation_user_id: Optional[str] = Form(None),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    """Undo an applied consolidation plan."""
    try:
        counts = _consolidator(agent_id, with_model=False).restore(
            plan_id,
            memory_id=consolidation_memory_id.strip(),
            user_id=(consolidation_user_id or "").strip() or None,
            approved_by=approved_by,
        )
        _last_actions[agent_id] = {
            "kind": "consolidation-restored",
            "message": (
                f"Undid consolidation {plan_id[:20]}: {counts['entities']} merge(s), "
                f"{counts['attributes']} retired fact(s) and {counts['rows']} hidden "
                f"row(s) restored, {counts['facts_removed']} added fact(s) removed"
            ),
            "at": datetime.now().isoformat(timespec="seconds"),
        }
    except Exception as exc:
        _last_actions[agent_id] = {"kind": "error", "message": str(exc)}
    return _redirect(
        agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
    )


@router.post("/learning-control-plane/manager-answer")
async def answer_manager_question(
    agent_id: str = Form(...),
    question_id: str = Form(...),
    answer: str = Form(...),
    content: Optional[str] = Form(None),
    approved_by: Optional[str] = Form(None),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    """Answer a question the memory manager asked: replace the memory it
    was about with the given text, or keep the memory as it is."""
    if ui_read_only():
        raise HTTPException(status_code=403, detail="This console is read-only")

    def work() -> Dict[str, Any]:
        from ...memagent import MemAgent

        agent = MemAgent.load(agent_id, memory_provider=_state["provider"])
        text = (content or "").strip() if answer == "replace" else ""
        if answer == "replace" and not text:
            raise ValueError("Write what the memory should say, or keep it as it is")
        return agent.answer_memory_question(
            question_id, text or None, by=(approved_by or "").strip() or "console"
        )

    try:
        closed = await asyncio.to_thread(work)
        _last_actions[agent_id] = {
            "kind": "manager-answered",
            "message": (
                "Memory replaced; the old value is in its history"
                if closed.get("status") == "answered"
                else "Kept the memory as it was"
            ),
            "at": datetime.now().isoformat(timespec="seconds"),
        }
        from ..inbox import clear_cache

        clear_cache()
    except Exception as exc:
        _last_actions[agent_id] = {"kind": "error", "message": str(exc)}
    response = _redirect(
        agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
    )
    return response


__all__ = ["router"]


@router.post("/learning-control-plane/refine")
async def run_refine_cycle(
    agent_id: str = Form(...),
    dry_run: Optional[str] = Form(None),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    """Run one refine cycle now: the upkeep jobs once, in their fixed order."""
    from starlette.concurrency import run_in_threadpool

    planning = str(dry_run or "").strip().lower() in {"1", "true", "on"}

    def _run() -> Dict[str, Any]:
        from ...memagent import MemAgent

        agent = MemAgent.load(agent_id, memory_provider=_state["provider"])
        return agent.refine(dry_run=planning, trigger="manual")

    try:
        report = await run_in_threadpool(_run)
        _last_actions[agent_id] = {
            "kind": "refine",
            "message": (
                f"Refine cycle {'planned' if planning else report['status']}: "
                f"{report['changed']} change(s), {report['waiting']} plan(s) "
                "waiting for review"
            ),
            "report": report,
            "at": datetime.now().isoformat(timespec="seconds"),
        }
    except Exception as exc:
        logger.error("Refine cycle failed for %s: %s", agent_id, exc)
        _last_actions[agent_id] = {
            "kind": "error",
            "message": f"The refine cycle could not run: {exc}",
        }
    response = _redirect(
        agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
    )
    response.headers["location"] += "#refine-cycles"
    return response


@router.post("/learning-control-plane/refine-schedule")
async def set_refine_schedule(
    agent_id: str = Form(...),
    enabled: str = Form(...),
    memory_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
):
    """Switch an agent's upkeep to one scheduled refine cycle, or back to the
    separate per-turn counters."""
    from starlette.concurrency import run_in_threadpool

    turn_on = str(enabled).strip().lower() in {"1", "true", "on"}

    def _apply() -> str:
        from ...memagent import MemAgent

        agent = MemAgent.load(agent_id, memory_provider=_state["provider"])
        agent.with_refine_cycle(turn_on)
        note = ""
        if turn_on:
            try:
                agent.schedule_refine_cycle()
                note = (
                    f" A cycle is scheduled every {agent.refine_interval_hours:g} "
                    "hours on the automation worker."
                )
            except Exception as exc:
                note = (
                    " It is not scheduled (automations are unavailable: "
                    f"{exc}); run it from here or with agent.refine()."
                )
        else:
            try:
                store = agent._require_automations().store
                for job in store.list_jobs(agent_id=agent_id, enabled=None):
                    if job.action_type == "refine_cycle":
                        store.pause_job(job.job_id)
            except Exception as exc:
                logger.debug("Refine schedule not paused: %s", exc)
        agent.save()
        return note

    try:
        note = await run_in_threadpool(_apply)
        _last_actions[agent_id] = {
            "kind": "refine_cycle",
            "message": (
                "Upkeep now runs as one refine cycle; the per-turn counters are off."
                + note
                if turn_on
                else "Upkeep is back on its per-turn counters."
            ),
            "at": datetime.now().isoformat(timespec="seconds"),
        }
    except Exception as exc:
        logger.error("Refine cycle setting failed for %s: %s", agent_id, exc)
        _last_actions[agent_id] = {
            "kind": "error",
            "message": f"The setting was not saved: {exc}",
        }
    response = _redirect(
        agent_id, memory_id=memory_id, user_id=user_id, thread_id=thread_id
    )
    response.headers["location"] += "#refine-cycles"
    return response
