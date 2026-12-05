"""Prospection loop HTML page and API routes for the Memorizz local UI."""

import asyncio
import logging
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from ..helpers import (
    _build_agent_nav_items,
    _extract_agent_persona_name,
    _json_object,
    _load_agent,
    _save_agent_fields,
)
from ..security import ui_read_only
from ..state import _state, templates

logger = logging.getLogger(__name__)
router = APIRouter(tags=["prospection"])

#: How long a loaded agent is reused between polls of one page.
AGENT_TTL = 120.0
_agents: Dict[str, Tuple[float, Any, Any]] = {}


def _policy_of(record: Any):
    from ...prospection import ProspectionPolicy

    if isinstance(record, dict):
        value = record.get("prospection")
        if value is None:
            value = record.get("proactive")
    else:
        value = getattr(record, "prospection", None)
        if value is None:
            value = getattr(record, "proactive", None)
    try:
        return ProspectionPolicy.from_value(value)
    except ValueError:
        return ProspectionPolicy.off()


def _live_agent(agent_id: str, record: Any) -> Any:
    """Reuse a loaded MemAgent briefly across page polls."""
    from ...memagent import MemAgent

    provider = _state.get("provider")
    settings = _policy_of(record).to_dict()
    cached = _agents.get(agent_id)
    now = time.monotonic()
    if (
        cached
        and now - cached[0] < AGENT_TTL
        and cached[2] == settings
        and getattr(cached[1], "memory_provider", None) is provider
    ):
        return cached[1]
    agent = MemAgent.load(agent_id, memory_provider=provider)
    _agents[agent_id] = (now, agent, settings)
    return agent


def _forget_agent(agent_id: str) -> None:
    _agents.pop(agent_id, None)


def _latest_thread(agent_id: str, memory_id: Optional[str]) -> Optional[str]:
    if not memory_id:
        return None
    try:
        from ...cli.conversations import latest_thread_id

        return latest_thread_id(
            _state["provider"], memory_id, user_id=None, agent_id=agent_id
        )
    except Exception:
        return None


@contextmanager
def _turn_lock(agent_id: str):
    """Hold the same lock a playground chat turn holds so runs never interleave."""
    from ...streaming import execution_lock

    lock = execution_lock(("ui", agent_id))
    lock.acquire()
    try:
        yield
    finally:
        lock.release()


def _parse_seconds(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise HTTPException(
            status_code=400, detail="seconds must be a non-negative integer"
        )
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail="seconds must be a non-negative integer"
        ) from exc
    if parsed < 0:
        raise HTTPException(
            status_code=400, detail="seconds must be a non-negative integer"
        )
    return parsed


def _state_payload(
    agent_id: str, record: Any, *, with_usage: bool = True
) -> Dict[str, Any]:
    policy = _policy_of(record)
    payload: Dict[str, Any] = {
        "enabled": policy.enabled,
        "level": policy.level if policy.enabled else "off",
        "label": policy.label,
        "tick_mode": policy.tick_mode,
        "clock_interval_minutes": policy.clock_interval_minutes,
        "event_triggers": list(policy.event_triggers),
        "shadow": bool(policy.enabled and policy.shadow),
        "surface_to_main_thread": bool(
            policy.enabled and not policy.shadow and policy.surface_to_main_thread
        ),
        "surface_to_main_thread_setting": bool(policy.surface_to_main_thread),
        "auto_run_max_risk_tier": policy.auto_run_max_risk_tier,
        "min_score": policy.min_score,
        "top_k_to_main_thread": policy.top_k_to_main_thread,
        "max_seeds_per_pass": policy.max_seeds_per_pass,
        "default_expiry_hours": policy.default_expiry_hours,
        "cooldown_seconds": policy.cooldown_seconds,
        "snooze_seconds": policy.snooze_seconds,
        "auto_after": policy.auto_after,
        "adaptive_budget": bool(policy.adaptive_budget),
        "predict": bool(policy.enabled and policy.predict),
        "scan": bool(policy.scan_tools),
        "scan_tools": list(policy.scan_tools),
        "allow_external_actions": bool(policy.allow_external_actions),
        "token_budget_per_day": policy.token_budget_per_day,
        "daily_evaluations": policy.daily_evaluations,
        "daily_actions": policy.daily_actions,
        "seed_weights": policy.seed_weight_map(),
    }
    if with_usage:
        from ...prospection import (
            ProspectStore,
            effective_token_budget,
            reconcile_store,
        )

        store = ProspectStore(_state.get("provider"), agent_id)
        if not ui_read_only():
            reconcile_store(store)
            store.expire_stale(adaptive_budget=policy.adaptive_budget)
        state = store.load_state()
        today = time.strftime("%Y-%m-%d", time.gmtime())
        same_day = state.get("day") == today
        recent = store.list_prospects(limit=12)
        if policy.enabled or recent:
            payload.update(
                evaluations_today=int(state.get("daily_runs") or 0) if same_day else 0,
                evaluations_allowed=policy.daily_evaluations,
                actions_today=int(state.get("daily_actions") or 0) if same_day else 0,
                actions_allowed=policy.daily_actions,
                tokens_used_today=int(state.get("daily_tokens") or 0)
                if same_day
                else 0,
                token_budget_effective=effective_token_budget(policy, state),
                budget_multiplier=round(
                    float(state.get("budget_multiplier", 1.0) or 1.0), 4
                ),
                snoozed_until=(
                    state.get("snoozed_until")
                    if float(state.get("snoozed_until") or 0) > time.time()
                    else None
                ),
                usage=dict(state.get("usage") or {}),
                recent=[p.to_dict() for p in recent],
            )
    return payload


@router.get("/agents/{agent_id}/prospection", response_class=HTMLResponse)
async def agent_prospection_page(request: Request, agent_id: str):
    """Dedicated Prospection Loop inspector, prospect queue, metrics, and policy page."""
    if not _state.get("provider"):
        return RedirectResponse(url="/", status_code=302)
    agent = await asyncio.to_thread(_load_agent, agent_id)
    memory_ids = list(getattr(agent, "memory_ids", None) or [])
    default_memory_id = str(memory_ids[0]) if memory_ids else ""
    return templates.TemplateResponse(
        "agent_prospection.html",
        {
            "request": request,
            "active_page": "agents",
            "active_agent_id": agent_id,
            "agents_nav": _build_agent_nav_items(active_agent_id=agent_id),
            "agent_id": agent_id,
            "agent_name": _extract_agent_persona_name(agent),
            "default_memory_id": default_memory_id,
            "memory_ids": memory_ids,
            "read_only": bool(ui_read_only()),
        },
    )


@router.get("/api/agents/{agent_id}/prospection")
def prospection_state(agent_id: str):
    """Current prospection configuration, token budget, and recent prospects.

    A plain ``def`` (FastAPI's thread pool): the agent load and the store
    reads stay off the event loop."""
    return _state_payload(agent_id, _load_agent(agent_id))


@router.post("/api/agents/{agent_id}/prospection")
async def prospection_configure(request: Request, agent_id: str):
    """Configure prospection policy settings and save them on the agent."""
    from ...prospection import ProspectionPolicy, ProspectStore

    record = _load_agent(agent_id)
    body = await _json_object(request)
    current = _policy_of(record)
    raw_level = body.get("level")
    level = (
        str(
            raw_level
            if raw_level is not None
            else (current.level if current.enabled else "off")
        )
        .strip()
        .lower()
    )
    try:
        if level in ("off", "none", "false"):
            policy = ProspectionPolicy.off()
        else:
            settings = current.to_dict() if current.enabled else {}
            settings.update(
                enabled=True,
                level="high" if level == "ultra" else level,
            )
            if "level" in body and "auto_run_max_risk_tier" not in body:
                settings.pop("auto_run_max_risk_tier", None)
            if level == "ultra":
                settings["predict"] = True
            if "tick_mode" in body:
                settings["tick_mode"] = str(body.get("tick_mode") or "event")
            if "clock_interval_minutes" in body:
                settings["clock_interval_minutes"] = body.get("clock_interval_minutes")
                settings.pop("scan_interval_seconds", None)
            if "event_triggers" in body:
                settings["event_triggers"] = body.get("event_triggers")
            if "shadow" in body:
                settings["shadow"] = bool(body.get("shadow"))
            if "surface_to_main_thread" in body:
                settings["surface_to_main_thread"] = bool(
                    body.get("surface_to_main_thread")
                )
            if "adaptive_budget" in body:
                settings["adaptive_budget"] = bool(body.get("adaptive_budget"))
            if "predict" in body:
                settings["predict"] = bool(body.get("predict"))
            if "scan_tools" in body:
                settings["scan_tools"] = body.get("scan_tools")
            elif "scan" in body:
                settings["scan_tools"] = ("*",) if body.get("scan") else ()
            if "allow_external_actions" in body:
                settings["allow_external_actions"] = bool(
                    body.get("allow_external_actions")
                )
            for num_key in (
                "token_budget_per_day",
                "daily_evaluations",
                "daily_actions",
                "cooldown_seconds",
                "max_seeds_per_pass",
                "top_k_to_main_thread",
                "min_score",
                "auto_run_max_risk_tier",
                "default_expiry_hours",
                "auto_after",
                "snooze_seconds",
            ):
                if (
                    num_key in body
                    and body.get(num_key) is not None
                    and body.get(num_key) != ""
                ):
                    settings[num_key] = body.get(num_key)
            if "seed_weights" in body and isinstance(body.get("seed_weights"), dict):
                settings["seed_weights"] = body.get("seed_weights")
            policy = ProspectionPolicy.from_value(settings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    await asyncio.to_thread(
        _save_agent_fields,
        record,
        prospection=policy.to_dict() if policy.enabled else None,
        proactive=None,
    )
    if policy.enabled and "level" in body:

        def _wake() -> None:
            store = ProspectStore(_state.get("provider"), agent_id)
            if float(store.load_state().get("snoozed_until") or 0) > time.time():
                store.update_state(lambda state: state.update(snoozed_until=0))

        await asyncio.to_thread(_wake)
    _forget_agent(agent_id)
    return await asyncio.to_thread(_state_payload, agent_id, _load_agent(agent_id))


@router.get("/api/agents/{agent_id}/prospection/metrics")
async def prospection_metrics(agent_id: str):
    """Quantitative outcome trace metrics for tuning the prospection loop."""
    record = _load_agent(agent_id)

    def _metrics() -> Dict[str, Any]:
        from ...prospection import ProspectStore, reconcile_store

        policy = _policy_of(record)
        store = ProspectStore(_state.get("provider"), agent_id)
        readonly = ui_read_only()
        if not readonly:
            reconcile_store(store)
        return store.metrics(policy, expire=not readonly)

    return await asyncio.to_thread(_metrics)


@router.get("/api/agents/{agent_id}/prospection/capabilities")
async def prospection_capabilities(
    agent_id: str,
    memory_id: Optional[str] = Query(None),
):
    """Live tools (with deterministic risk tiers), saved workflows, and active skills."""
    record = _load_agent(agent_id)

    def _caps() -> Dict[str, Any]:
        from ...prospection import CapabilityCatalog

        agent = _live_agent(agent_id, record)
        return CapabilityCatalog.from_agent(
            agent, memory_id=memory_id or None
        ).to_dict()

    try:
        return await asyncio.to_thread(_caps)
    except Exception as exc:
        logger.debug(
            "Could not load prospection capabilities for %s: %s", agent_id, exc
        )
        return {"tools": [], "workflows": [], "skills": []}


@router.get("/api/agents/{agent_id}/prospection/prospects")
async def prospection_list(
    agent_id: str,
    status: Optional[str] = Query(None),
    memory_id: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
):
    """List stored prospects for this agent, optionally filtered by status or memory_id."""
    record = _load_agent(agent_id)

    def _list() -> Dict[str, Any]:
        from ...prospection import ProspectStore, reconcile_store

        policy = _policy_of(record)
        store = ProspectStore(_state.get("provider"), agent_id)
        if not ui_read_only():
            reconcile_store(store)
            store.expire_stale(adaptive_budget=policy.adaptive_budget)
        status_filter = str(status or "").strip().lower() or None
        if status_filter == "expired_or_stale":
            items = [
                p
                for p in store.list_prospects(
                    memory_id=memory_id or None, include_expired=True, limit=limit
                )
                if p.status in ("expired", "stale")
            ]
        else:
            items = store.list_prospects(
                status=status_filter,
                memory_id=memory_id or None,
                include_expired=True,
                limit=limit,
            )
        serialized: List[Dict[str, Any]] = [p.to_dict() for p in items]
        return {"prospects": serialized, "total": len(serialized)}

    return await asyncio.to_thread(_list)


@router.delete("/api/agents/{agent_id}/prospection/prospects")
async def prospection_forget(agent_id: str):
    """Clear stored prospects and scheduler state for this agent."""
    if ui_read_only():
        raise HTTPException(status_code=403, detail="UI is in read-only mode")
    _load_agent(agent_id)

    def _clear() -> bool:
        from ...prospection import ProspectStore

        return ProspectStore(_state.get("provider"), agent_id).forget()

    deleted = await asyncio.to_thread(_clear)
    return {"ok": True, "deleted": bool(deleted)}


@router.post("/api/agents/{agent_id}/prospection/prospects")
async def prospection_run(request: Request, agent_id: str):
    """Run one prospection pass for the active conversation/memory."""
    record = _load_agent(agent_id)
    if not _policy_of(record).enabled:
        return {"status": "disabled", "prospects": [], "suggestions": []}
    body = await _json_object(request, required=False)
    memory_id = str(body.get("memory_id") or "").strip() or None
    trigger = str(body.get("trigger") or "event")
    activity = body.get("activity")
    if activity is not None and not isinstance(activity, (str, dict)):
        raise HTTPException(status_code=400, detail="activity is text or an object")

    def evaluate() -> Dict[str, Any]:
        agent = _live_agent(agent_id, record)
        engine = agent.prospection_engine
        return engine.evaluate(
            activity,
            memory_id=memory_id,
            thread_id=_latest_thread(agent_id, memory_id),
            trigger=trigger,
            force=bool(body.get("force")),
            acting_lock=lambda: _turn_lock(agent_id),
        )

    try:
        result = await asyncio.to_thread(evaluate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("Prospection evaluation failed: %s", type(exc).__name__)
        return {"status": "unavailable", "prospects": [], "suggestions": []}
    serialized = [item.to_dict() for item in result.get("prospects") or []]
    return {
        "status": result["status"],
        "reason_code": result.get("reason_code") or result["status"],
        "explanation": result.get("explanation") or "",
        "prospects": serialized,
        "suggestions": serialized,
    }


@router.post("/api/agents/{agent_id}/prospection/prospects/{prospect_id}/{action}")
async def prospection_answer(
    request: Request, agent_id: str, prospect_id: str, action: str
):
    """Act on a prospect: ``accept``, ``dismiss``, ``defer``, ``snooze``, or ``outcome``."""
    record = _load_agent(agent_id)
    if action not in ("accept", "dismiss", "defer", "snooze", "outcome"):
        raise HTTPException(status_code=404, detail="Unknown action")
    body = await _json_object(request, required=False)

    seconds = _parse_seconds(body.get("seconds")) if action == "snooze" else None
    hours: Optional[int] = None
    if action == "defer" and body.get("hours") is not None:
        raw_h = body.get("hours")
        if isinstance(raw_h, bool):
            raise HTTPException(
                status_code=400, detail="hours must be a positive integer"
            )
        try:
            hours = int(raw_h)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400, detail="hours must be a positive integer"
            ) from exc
        if hours < 1:
            raise HTTPException(
                status_code=400, detail="hours must be a positive integer"
            )

    outcome_value = (
        str(body.get("outcome") or "").strip().lower() if action == "outcome" else ""
    )
    if action == "outcome" and not outcome_value:
        raise HTTPException(status_code=400, detail="outcome is required")

    def answer() -> Dict[str, Any]:
        engine = _live_agent(agent_id, record).prospection_engine
        if action == "accept":
            run = bool(body.get("run"))
            if run:
                with _turn_lock(agent_id):
                    return engine.accept(prospect_id, run=True).to_dict()
            return engine.accept(prospect_id, run=False).to_dict()
        if action == "dismiss":
            return engine.dismiss(prospect_id).to_dict()
        if action == "defer":
            return engine.defer(prospect_id, hours=hours).to_dict()
        if action == "outcome":
            return engine.record_outcome(prospect_id, outcome_value).to_dict()
        engine.get(prospect_id)  # 404 if unknown
        engine.snooze(seconds)
        return {"id": prospect_id, "prospect_id": prospect_id, "status": "deferred"}

    try:
        item = await asyncio.to_thread(answer)
        return {"ok": True, "prospect": item, "suggestion": item}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Prospect not found") from exc
    except ValueError as exc:
        status_code = 400 if action == "outcome" else 409
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc


@router.post("/api/agents/{agent_id}/prospection/snooze")
async def prospection_snooze(request: Request, agent_id: str):
    """Snooze prospection passes for ``seconds`` (0 wakes immediately)."""
    record = _load_agent(agent_id)
    body = await _json_object(request, required=False)
    seconds = _parse_seconds(body.get("seconds"))

    def snooze() -> None:
        _live_agent(agent_id, record).prospection_engine.snooze(seconds)

    await asyncio.to_thread(snooze)
    return await asyncio.to_thread(_state_payload, agent_id, record)
