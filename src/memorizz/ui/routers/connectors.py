# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Connectors: connect a service once, then switch it on for any agent.

The page lists each connector with its health and a switch per agent, and a
gallery of ready-made ones. Signing in, testing and listing tools happen once
for the account; an agent's own choices (which tools, approval) stay on the
agent. The per-agent MCP API in ``mcp.py`` keeps working for agents and
scripts that set up their own servers.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from ...mcp import MCPClientManager, catalog, connectors
from ...mcp.audit import MCPAuditLogger
from ...mcp.credentials import EncryptedFileCredentialStore
from .. import connectors_view
from .. import integrations_view as view
from ..connection import ui_is_read_only
from ..dashboard import relative_time
from ..helpers import (
    _build_agent_nav_items,
    _extract_agent_identifier,
    _extract_agent_persona_name,
    _list_agents,
    _load_agent,
)
from ..state import _state, templates
from .mcp import (
    _agent_servers,
    _callback_url,
    _created_template,
    _local_path,
    _raise_client_error,
    _save_servers,
    _tool_cache_path,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["connectors"])


# ------------------------------------------------------------------ agents


def _agents() -> List[Tuple[Any, str, str]]:
    """``(agent, agent_id, name)`` for every agent the store holds."""
    try:
        agents = list(_list_agents() or [])
    except Exception as exc:
        logger.error("Failed to list agents for connectors: %s", exc)
        return []
    rows = []
    for agent in agents:
        agent_id = _extract_agent_identifier(agent)
        if agent_id:
            rows.append((agent, agent_id, _extract_agent_persona_name(agent)))
    return rows


def _agent_rows(agents: List[Tuple[Any, str, str]]) -> List[Dict[str, Any]]:
    return [
        {"agent_id": agent_id, "name": name, "servers": _agent_servers(agent)}
        for agent, agent_id, name in agents
    ]


def _save_agent(agent: Any, agent_id: str, servers: List[Dict[str, Any]]) -> None:
    """Save an agent's servers, completed from their connectors."""
    manager = MCPClientManager(owner_id=agent_id, servers=servers)
    _save_servers(agent, manager.server_dicts())


def adopt_agents(agents: List[Tuple[Any, str, str]]) -> int:
    """Turn the connections agents set up on their own into connectors.

    Runs when the page opens, so connections made before connectors existed
    (or by a script) show up here. An agent whose connections can't be
    adopted keeps them as they are.
    """
    if ui_is_read_only():
        return 0
    store = EncryptedFileCredentialStore()
    adopted = 0
    for agent, agent_id, name in agents:
        servers = _agent_servers(agent)
        if not any(
            isinstance(server, dict) and not server.get("connector")
            for server in servers
        ):
            continue
        try:
            updated, stale = connectors.adopt(
                agent_id, servers, agent_name=name, credential_store=store
            )
            if updated == servers:
                continue
            _save_agent(agent, agent_id, updated)
            for ref in stale:
                store.delete(ref)
            adopted += 1
        except Exception as exc:
            logger.warning(
                "Could not move %s's connections to connectors: %s", name, exc
            )
    return adopted


def _agent_by_id(agent_id: str) -> Tuple[Any, str]:
    agent = _load_agent(agent_id)
    return agent, _extract_agent_persona_name(agent)


# -------------------------------------------------------------------- page


@router.get("/connectors", response_class=HTMLResponse)
async def connectors_page(request: Request):
    if not _state.get("provider"):
        return RedirectResponse(url="/connect", status_code=302)
    agents = await asyncio.to_thread(_agents)
    if await asyncio.to_thread(adopt_agents, agents):
        agents = await asyncio.to_thread(_agents)
    records = connectors.load()
    manager = connectors.manager()
    statuses = manager.connection_status().get("servers", [])
    now = datetime.now(timezone.utc)
    page = connectors_view.build(
        records,
        statuses,
        view.read_jsonl_tail(MCPAuditLogger().path) if records else [],
        agents=_agent_rows(agents),
        tool_cache=connectors_view.with_listings(
            view.load_tool_cache(_tool_cache_path()) if records else {},
            records,
            connectors.tool_listings(),
        ),
        now=now,
    )
    selected_agent = str(request.query_params.get("agent_id") or "").strip()
    return templates.TemplateResponse(
        "connectors.html",
        {
            "request": request,
            "provider_type": _state.get("provider_type"),
            "connection_info": _state.get("connection_info"),
            "agents_nav": _build_agent_nav_items(
                active_agent_id=selected_agent or None,
                agents=[agent for agent, _, _ in agents],
            ),
            "active_agent_id": selected_agent,
            "active_page": "connectors",
            "page": page,
            "records": records,
            "agents": [
                {"agent_id": agent_id, "name": name} for _, agent_id, name in agents
            ],
            "presets": catalog.presets(),
            "error_hints": view.ERROR_HINTS,
            "generated_at": now,
            "relative_time": relative_time,
            "oauth_result": request.query_params.get("oauth"),
            "oauth_server": request.query_params.get("server"),
            "selected": request.query_params.get("connector")
            or request.query_params.get("server"),
            "read_only": ui_is_read_only(),
            "created_template": _created_template(request.query_params.get("created")),
        },
    )


# --------------------------------------------------------------------- API


async def _json(request: Request) -> Dict[str, Any]:
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    return payload if isinstance(payload, dict) else {}


def _require(name: str) -> Dict[str, Any]:
    record = connectors.get(name)
    if record is None:
        raise HTTPException(status_code=404, detail=f"No connector named '{name}'")
    return record


def _enable_on(agent_id: str, name: str) -> Dict[str, Any]:
    agent = _load_agent(agent_id)
    servers = connectors.enable(_agent_servers(agent), name)
    _save_agent(agent, agent_id, servers)
    server = next(item for item in servers if item.get("connector") == name)
    return {"agent_id": agent_id, "server_name": server["name"]}


def _agent_ids(payload: Dict[str, Any]) -> List[str]:
    """The agents a request switches the connector on for."""
    values = payload.get("agent_ids")
    ids = [str(value).strip() for value in values] if isinstance(values, list) else []
    single = str(payload.get("agent_id") or "").strip()
    if single:
        ids.append(single)
    return [value for value in dict.fromkeys(ids) if value]


def _created(record: Dict[str, Any], agent_ids: List[str]) -> Dict[str, Any]:
    status = (
        connectors.manager().connection_status(record["name"]).get("servers") or [{}]
    )[0]
    body: Dict[str, Any] = {
        "ok": True,
        "connector": record,
        # What the shared catalog script reads after attaching.
        "server": {
            "name": record["name"],
            "connector": record["name"],
            "auth": record.get("auth") or {},
            "authenticated": bool(status.get("authenticated")),
        },
    }
    if agent_ids:
        body["enabled"] = [
            _enable_on(agent_id, record["name"]) for agent_id in agent_ids
        ]
    return body


@router.get("/api/connectors")
async def api_connectors():
    records = connectors.load()
    statuses = connectors.manager().connection_status().get("servers", [])
    return {"ok": True, "connectors": records, "status": statuses}


@router.post("/api/connectors/presets/{preset}")
async def api_connect_preset(preset: str, request: Request):
    """Connect a ready-made connector (or update its OAuth client or token).

    With ``agent_ids`` (or ``agent_id``) the connector is also switched on
    for those agents.
    """
    payload = await _json(request)
    try:
        key = catalog.preset_key(preset)
        config = catalog.preset_config(
            key,
            name=str(payload.get("name") or "").strip() or None,
            redirect_uri=_callback_url(request),
            client_id=str(payload.get("client_id") or "").strip() or None,
            client_secret=str(payload.get("client_secret") or "").strip() or None,
            token=str(payload.get("token") or "").strip() or None,
        )
        existing = connectors.get(config["connector"])
        if existing is not None and not (
            payload.get("client_id")
            or payload.get("client_secret")
            or payload.get("token")
        ):
            record = existing
        else:
            if existing is not None and config["auth"].get("type") == "oauth":
                # A new secret alone keeps the client ID already saved.
                kept = (existing.get("auth") or {}).get("client_id")
                if kept and not config["auth"].get("client_id"):
                    config["auth"]["client_id"] = kept
            record = await asyncio.to_thread(
                connectors.save,
                config,
                title=config["title"],
                preset=key,
            )
        return await asyncio.to_thread(_created, record, _agent_ids(payload))
    except HTTPException:
        raise
    except Exception as exc:
        _raise_client_error(exc)


@router.post("/api/connectors")
async def api_create_connector(request: Request):
    """Add a custom connector from a server configuration (secrets allowed)."""
    payload = await _json(request)
    config = (
        payload.get("config") if isinstance(payload.get("config"), dict) else payload
    )
    try:
        name = str(config.get("name") or "").strip()
        if connectors.get(name) is not None and not payload.get("replace"):
            raise HTTPException(
                status_code=409,
                detail=f"A connector named '{name}' already exists. Pick another name.",
            )
        record = await asyncio.to_thread(
            connectors.save,
            {key: value for key, value in config.items() if key != "connector"},
            title=str(payload.get("title") or config.get("title") or name),
        )
        return await asyncio.to_thread(_created, record, _agent_ids(payload))
    except HTTPException:
        raise
    except Exception as exc:
        _raise_client_error(exc)


@router.post("/api/connectors/{name}")
async def api_update_connector(name: str, request: Request):
    """Edit a connector: its location, sign-in settings, title or secrets."""
    record = _require(name)
    payload = await _json(request)
    config = connectors.server_config(record)
    for key in connectors.CONNECTION_FIELDS:
        if key in payload and key != "auth":
            config[key] = payload[key]
    for key in ("env", "headers"):
        if isinstance(payload.get(key), dict) and payload[key]:
            config[key] = payload[key]
    auth = dict(config.get("auth") or {})
    if isinstance(payload.get("auth"), dict):
        for key, value in payload["auth"].items():
            if key == "credential_ref":
                continue
            if key in ("token", "client_secret") and not value:
                continue  # blank keeps the stored secret
            auth[key] = value
    config["auth"] = auth
    try:
        updated = await asyncio.to_thread(
            connectors.save, config, title=payload.get("title") or None
        )
    except Exception as exc:
        _raise_client_error(exc)
    return {"ok": True, "connector": updated}


def _remove(name: str) -> List[str]:
    detached = []
    for agent, agent_id, agent_name in _agents():
        servers = _agent_servers(agent)
        if name not in connectors.enabled_on(servers):
            continue
        _save_agent(agent, agent_id, connectors.disable(servers, name))
        detached.append(agent_name)
    connectors.delete(name)
    return detached


@router.delete("/api/connectors/{name}")
async def api_remove_connector(name: str):
    """Remove a connector everywhere: every agent loses it, credentials go."""
    _require(name)
    detached = await asyncio.to_thread(_remove, name)
    return {"ok": True, "removed": name, "agents": detached}


@router.post("/api/connectors/{name}/authorize")
async def api_connector_authorize(name: str, request: Request):
    _require(name)
    payload = await _json(request)
    return_to = _local_path(payload.get("return_to")) or (
        f"/connectors?{urlencode({'connector': name})}"
    )
    manager = connectors.manager()
    try:
        return await asyncio.to_thread(manager.begin_oauth, name, return_to=return_to)
    except Exception as exc:
        _raise_client_error(exc)


@router.delete("/api/connectors/{name}/sign-in")
async def api_connector_sign_out(name: str):
    _require(name)
    return {"ok": True, "signed_out": connectors.sign_out(name)}


def _remember_listing(name: str, result: Any) -> None:
    record = connectors.get(name)
    if not record or not isinstance(result, dict) or not result.get("ok"):
        return
    try:
        view.store_tool_list(
            _tool_cache_path(),
            connectors.OWNER_ID,
            connectors.server_config(record),
            result,
        )
    except OSError as exc:
        logger.warning("Could not store the connector's tool list: %s", exc)


@router.post("/api/connectors/{name}/test")
async def api_connector_test(name: str):
    _require(name)
    manager = connectors.manager()
    try:
        result = await asyncio.to_thread(manager.test_connection, name)
    except Exception as exc:
        _raise_client_error(exc)
    _remember_listing(name, result)
    return result


@router.get("/api/connectors/{name}/tools")
async def api_connector_tools(name: str):
    _require(name)
    manager = connectors.manager()
    try:
        result = await asyncio.to_thread(manager.list_tools, name)
    except Exception as exc:
        _raise_client_error(exc)
    _remember_listing(name, result)
    return result


@router.post("/api/connectors/{name}/agents/{agent_id}")
async def api_connector_agent(name: str, agent_id: str, request: Request):
    """Switch a connector on or off for one agent."""
    _require(name)
    payload = await _json(request)
    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        raise HTTPException(status_code=400, detail="enabled must be true or false")

    def apply() -> Dict[str, Any]:
        agent = _load_agent(agent_id)
        servers = _agent_servers(agent)
        updated = (
            connectors.enable(servers, name)
            if enabled
            else connectors.disable(servers, name)
        )
        if updated != servers:
            _save_agent(agent, agent_id, updated)
        return {
            "ok": True,
            "connector": name,
            "agent_id": agent_id,
            "enabled": name in connectors.enabled_on(updated),
        }

    try:
        return await asyncio.to_thread(apply)
    except HTTPException:
        raise
    except Exception as exc:
        _raise_client_error(exc)


@router.post("/api/connectors/{name}/merge")
async def api_connector_merge(name: str, request: Request):
    """Move every agent from connector ``name`` to ``into``, then remove it.

    For two connectors that reach the same server with separate sign-ins:
    the agents keep their server names, so their tools keep theirs.
    """
    _require(name)
    payload = await _json(request)
    target = str(payload.get("into") or "").strip()
    _require(target)
    if target == name:
        raise HTTPException(status_code=400, detail="Pick a different connector")

    def apply() -> List[str]:
        moved = []
        for agent, agent_id, agent_name in _agents():
            servers, changed = connectors.repoint(_agent_servers(agent), name, target)
            if changed:
                _save_agent(agent, agent_id, servers)
                moved.append(agent_name)
        connectors.delete(name)
        return moved

    moved = await asyncio.to_thread(apply)
    return {"ok": True, "merged": name, "into": target, "agents": moved}


# ---------------------------------------------------------- old addresses


@router.get("/mcp")
async def mcp_moved(request: Request):
    """MCP connections became Connectors; old links (and sign-ins) land here."""
    params = dict(request.query_params)
    agent_id = params.pop("agent_id", None)
    if agent_id == connectors.OWNER_ID:
        agent_id = None
    if agent_id:
        params["agent_id"] = agent_id
    query = f"?{urlencode(params)}" if params else ""
    return RedirectResponse(url=f"/connectors{query}", status_code=302)


__all__ = ["adopt_agents", "router"]
