"""Backwards-compatible alias routes forwarding ``/proactive`` to ``/prospection``."""

from fastapi import APIRouter, Request

from . import prospection as _prospection

router = APIRouter(tags=["proactive"])

# Re-export internals for backwards compatibility with any callers/tests
_agents = _prospection._agents
_policy_of = _prospection._policy_of
_live_agent = _prospection._live_agent
_forget_agent = _prospection._forget_agent
_state_payload = _prospection._state_payload


@router.get("/api/agents/{agent_id}/proactive")
async def proactive_state(agent_id: str):
    return await _prospection.prospection_state(agent_id)


@router.post("/api/agents/{agent_id}/proactive")
async def proactive_configure(request: Request, agent_id: str):
    return await _prospection.prospection_configure(request, agent_id)


@router.post("/api/agents/{agent_id}/proactive/suggestions")
async def proactive_suggestions(request: Request, agent_id: str):
    return await _prospection.prospection_run(request, agent_id)


@router.post("/api/agents/{agent_id}/proactive/suggestions/{suggestion_id}/{action}")
async def proactive_answer(
    request: Request, agent_id: str, suggestion_id: str, action: str
):
    return await _prospection.prospection_answer(
        request, agent_id, suggestion_id, action
    )


@router.post("/api/agents/{agent_id}/proactive/snooze")
async def proactive_snooze(request: Request, agent_id: str):
    return await _prospection.prospection_snooze(request, agent_id)
