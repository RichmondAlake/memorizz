# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""What the Connectors page shows.

Each connector gets one row: its health (from its sign-in, the last check
and the audit log of every agent that uses it), its tools, and a switch per
agent. The shelf lists the ready-made connectors not yet connected.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from ..mcp import catalog, connectors
from ..mcp.models import MCPServerConfig
from . import integrations_view as view

# Services not yet connected, grouped by the work it takes to connect them.
EFFORT = (
    ("signin", "Sign in and go", "Approve access in the service and you're done."),
    ("token", "Paste a token", "Make a token in the service and paste it once."),
    (
        "app",
        "Register your own app first",
        "The service needs an app of yours. The form gives you the redirect "
        "address and links the steps.",
    ),
)


def effort(preset: Dict[str, Any]) -> str:
    """Which shelf group a ready-made connector belongs to."""
    if preset.get("needs_client"):
        return "app"
    if preset.get("auth") == "bearer":
        return "token"
    return "signin"


def initials(title: str) -> str:
    """Two letters for a service's badge, from its name's words."""
    cleaned = "".join(ch if ch.isalnum() else " " for ch in str(title or ""))
    words = [word for word in cleaned.split() if word]
    if not words:
        return "?"
    if len(words) == 1:
        return words[0][:2].capitalize()
    return (words[0][0] + words[1][0]).upper()


def usage_audit(
    audit: Iterable[Dict[str, Any]], agents: Iterable[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Audit entries of every agent, filed under the connector they used."""
    via: Dict[tuple, str] = {}
    for agent in agents:
        for server in agent.get("servers") or []:
            if isinstance(server, dict) and server.get("connector"):
                via[(str(agent.get("agent_id")), str(server.get("name")))] = str(
                    server["connector"]
                )
    rows = []
    for entry in audit:
        if not isinstance(entry, dict):
            continue
        owner = str(entry.get("owner_id") or "")
        name = str(entry.get("server_name") or "")
        connector = name if owner == connectors.OWNER_ID else via.get((owner, name))
        if connector:
            rows.append(
                {
                    **entry,
                    "owner_id": connectors.OWNER_ID,
                    "server_name": connector,
                    "agent_id": owner,
                }
            )
    return rows


def _location(record: Dict[str, Any]) -> Optional[tuple]:
    try:
        config = MCPServerConfig.model_validate(connectors.server_config(record))
    except Exception:
        return None
    return connectors._location(config)


def _preset_row(key: Optional[str]) -> Optional[Dict[str, Any]]:
    if not key:
        return None
    return next((row for row in catalog.presets() if row["key"] == key), None)


def with_listings(
    tool_cache: Optional[Dict[str, Any]],
    records: List[Dict[str, Any]],
    listings: Dict[str, Any],
) -> Dict[str, Any]:
    """The page's tool cache, with tools an agent listed for a connector
    filled in where the page has none of its own."""
    cache = dict(tool_cache or {})
    own = dict(cache.get(connectors.OWNER_ID) or {})
    for record in records:
        listing = listings.get(record["name"])
        if record["name"] in own or not isinstance(listing, dict):
            continue
        tools = listing.get("tools")
        if not isinstance(tools, list):
            continue
        entry = view.tool_cache_entry(
            connectors.server_config(record),
            {"ok": True, "tools": tools},
            datetime.now(timezone.utc),
        )
        if listing.get("listed_at"):
            entry["checked_at"] = str(listing["listed_at"])
        own[record["name"]] = entry
    cache[connectors.OWNER_ID] = own
    return cache


def build(
    records: List[Dict[str, Any]],
    statuses: Iterable[Dict[str, Any]],
    audit: Iterable[Dict[str, Any]],
    *,
    agents: List[Dict[str, Any]],
    tool_cache: Optional[Dict[str, Any]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    servers = []
    for record in records:
        config = connectors.server_config(record)
        config["title"] = record.get("title")
        servers.append(config)
    monitor = view.build_mcp_view(
        servers,
        statuses,
        usage_audit(audit, agents),
        owner_id=connectors.OWNER_ID,
        tool_cache=tool_cache,
        agents=[],
        now=now,
    )
    by_name = {record["name"]: record for record in records}
    locations = {record["name"]: _location(record) for record in records}
    # Agents that share a name are told apart by the start of their ID.
    names = Counter(str(agent["name"]) for agent in agents)
    status_by_name = {
        str(item.get("name") or ""): item for item in statuses if isinstance(item, dict)
    }
    used_by: Dict[str, List[Dict[str, Any]]] = {}
    for agent in agents:
        on = connectors.enabled_on(agent.get("servers") or [])
        for name, server_name in on.items():
            used_by.setdefault(name, []).append(
                {
                    "agent_id": agent["agent_id"],
                    "name": agent["name"],
                    "server_name": server_name,
                }
            )
    for row in monitor["rows"]:
        record = by_name.get(row["name"], {})
        found = catalog.preset_for(record)
        preset = _preset_row(found[0]) if found else None
        title = str(record.get("title") or row["name"])
        auth = record.get("auth") or {}
        users = used_by.get(row["name"], [])
        user_ids = {user["agent_id"] for user in users}
        # Only the later of two connectors to one server offers to merge
        # into the earlier one.
        order = (str(record.get("created_at") or ""), row["name"])
        twin = next(
            (
                other
                for other, location in locations.items()
                if other != row["name"]
                and location is not None
                and location == locations.get(row["name"])
                and (str(by_name[other].get("created_at") or ""), other) < order
            ),
            None,
        )
        needs_token = row["auth_type"] == "bearer" and not status_by_name.get(
            row["name"], {}
        ).get("authenticated")
        row.update(
            {
                "title": title,
                "initials": initials((preset or {}).get("title") or title),
                "preset": preset,
                "category": (preset or {}).get("category") or "Other",
                "needs_client": bool(
                    preset
                    and preset["needs_client"]
                    and row["auth_type"] == "oauth"
                    and not auth.get("client_id")
                ),
                "needs_token": needs_token,
                "agents": [
                    {
                        "agent_id": agent["agent_id"],
                        "name": agent["name"],
                        "hint": (
                            str(agent["agent_id"])[:8]
                            if names[str(agent["name"])] > 1
                            else ""
                        ),
                        "on": agent["agent_id"] in user_ids,
                    }
                    for agent in agents
                ],
                "agents_on": users,
                "twin": (
                    {"name": twin, "title": by_name[twin].get("title") or twin}
                    if twin
                    else None
                ),
                "search": " ".join(
                    (row["search"], title.lower(), (preset or {}).get("key", ""))
                ),
            }
        )
    connected = {
        found[0]
        for found in (catalog.preset_for(record) for record in records)
        if found
    }
    shelf: Dict[str, List[Dict[str, Any]]] = {key: [] for key, _, _ in EFFORT}
    for preset in catalog.presets():
        if preset["key"] in connected:
            continue
        preset = dict(preset)
        preset["initials"] = initials(preset["title"])
        shelf[effort(preset)].append(preset)
    totals = monitor["totals"]
    totals["agents_using"] = sum(
        1 for agent in agents if connectors.enabled_on(agent.get("servers") or [])
    )
    totals["agents"] = len(agents)
    return {
        "rows": monitor["rows"],
        "totals": totals,
        "window_days": monitor["window_days"],
        "shelf": [
            {"key": key, "title": title, "hint": hint, "presets": shelf[key]}
            for key, title, hint in EFFORT
            if shelf[key]
        ],
    }


__all__ = ["EFFORT", "build", "effort", "initials", "usage_audit", "with_listings"]
