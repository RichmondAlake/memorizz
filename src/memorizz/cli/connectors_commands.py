# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""``memorizz connectors``: connect a service once, switch it on per agent.

The same connectors as the UI's Connectors page: ``add`` connects one for
the account, ``login`` signs in once for every agent, and ``enable`` and
``disable`` choose which agents use it. ``/connect`` in a chat does all of
it for the agent you're talking to.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import typer
from rich.markup import escape

from ..mcp import catalog, connectors
from . import mcp_config

connectors_app = typer.Typer(
    help="Connect services (Notion, Gmail, GitHub, LinkedIn, X…) once and "
    "switch them on per agent.",
    no_args_is_help=True,
)


def _console(*, stderr: bool = False):
    from rich.console import Console

    return Console(stderr=stderr)


def _fail(message: str) -> None:
    _console(stderr=True).print(f"[red]{escape(message)}[/red]")
    raise typer.Exit(1)


# ------------------------------------------------------------------ agents


class _Agents:
    """The agents in the configured memory store, opened once per command."""

    def __init__(self) -> None:
        from .agent_commands import _provider

        self.provider = None
        self.records: List[Any] = []
        try:
            self.provider, _ = _provider()
            self.records = list(self.provider.list_memagents() or [])
        except Exception as exc:
            _console(stderr=True).print(
                f"[yellow]Agents not loaded:[/yellow] {escape(str(exc))}. Only this terminal's "
                "agent is updated."
            )

    def __enter__(self) -> "_Agents":
        return self

    def __exit__(self, *_: Any) -> None:
        close = getattr(self.provider, "close", None)
        if callable(close):
            close()

    def find(self, value: str) -> Optional[Any]:
        value = str(value or "").strip()
        for record in self.records:
            if value in (
                str(getattr(record, "agent_id", "")),
                getattr(record, "name", None),
            ):
                return record
        return None

    @staticmethod
    def servers(record: Any) -> List[Dict[str, Any]]:
        value = getattr(record, "mcp_servers", None)
        return [dict(item) for item in value] if isinstance(value, list) else []

    def save(self, record: Any, servers: List[Dict[str, Any]]) -> Any:
        """Save an agent's servers, completed from their connectors."""
        from ..mcp import MCPClientManager

        agent_id = str(getattr(record, "agent_id", ""))
        servers = MCPClientManager(owner_id=agent_id, servers=servers).server_dicts()
        updated = record.model_copy(update={"mcp_servers": servers})
        self.provider.store_memagent(updated)
        if mcp_config.has_server_config(agent_id):
            mcp_config.save_servers(servers, agent_id)
        self.records = [updated if item is record else item for item in self.records]
        return updated


def _target_owner(agents: _Agents, agent: Optional[str]) -> Tuple[Optional[Any], str]:
    """``(stored agent or None, owner id)`` for ``--agent`` or this terminal's agent."""
    if agent:
        record = agents.find(agent)
        if record is None:
            _fail(
                f"No agent named or with the ID '{agent}'. See `memorizz agents list`."
            )
        return record, str(record.agent_id)
    owner = mcp_config.current_owner_id()
    return agents.find(owner), owner


def _set_enabled(
    agents: _Agents, agent: Optional[str], name: str, on: bool
) -> Tuple[str, bool]:
    """Switch connector ``name`` on or off for one agent. ``(owner, changed)``."""
    record, owner = _target_owner(agents, agent)
    servers = (
        agents.servers(record) if record is not None else mcp_config.load_servers(owner)
    )
    updated = (
        connectors.enable(servers, name) if on else connectors.disable(servers, name)
    )
    if updated == servers:
        return owner, False
    if record is not None and agents.provider is not None:
        agents.save(record, updated)
    else:
        from ..mcp import MCPClientManager

        resolved = MCPClientManager(owner_id=owner, servers=updated).server_dicts()
        mcp_config.save_servers(resolved, owner)
    return owner, True


def _agent_label(agents: _Agents, owner: str) -> str:
    record = agents.find(owner)
    return str(getattr(record, "name", None) or owner) if record else owner


# ------------------------------------------------------------------ status


def _require(name: str) -> Dict[str, Any]:
    record = connectors.get(name)
    if record is None:
        known = ", ".join(row["name"] for row in connectors.load()) or "none yet"
        _fail(f"No connector named '{name}' (connected: {known}).")
    return record


def _needs(record: Dict[str, Any], status: Dict[str, Any]) -> str:
    """What a connector still needs, in a few words, or ``""``."""
    auth = record.get("auth") or {}
    kind = auth.get("type") or "none"
    found = catalog.preset_for(record)
    preset = catalog.PRESETS.get(found[0]) if found else None
    if (
        kind == "oauth"
        and preset
        and preset.get("needs_client")
        and not auth.get("client_id")
    ):
        return f"your {preset.get('client') or 'OAuth client'}"
    if kind == "bearer" and not status.get("authenticated"):
        return "a token"
    if kind == "oauth" and not status.get("authenticated"):
        return "sign-in"
    return ""


def _sign_in_hint(name: str, record: Dict[str, Any], need: str) -> str:
    if need == "sign-in":
        return f"memorizz connectors login {name}"
    if need == "a token":
        return f"memorizz connectors add {name} --token …"
    if need:
        return f"memorizz connectors add {name} --client-id …"
    return ""


@connectors_app.command("list")
def list_connectors(
    raw_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
):
    """Connectors on this account, their sign-in and the agents using them."""
    records = connectors.load()
    statuses = {
        item["name"]: item
        for item in connectors.manager().connection_status().get("servers", [])
    }
    with _Agents() as agents:
        used: Dict[str, List[str]] = {}
        own = 0
        for record in agents.records:
            servers = agents.servers(record)
            for name in connectors.enabled_on(servers):
                used.setdefault(name, []).append(
                    str(getattr(record, "name", None) or record.agent_id)
                )
            if any(not server.get("connector") for server in servers):
                own += 1
    rows = []
    for record in records:
        status = statuses.get(record["name"], {})
        need = _needs(record, status)
        rows.append(
            {
                "name": record["name"],
                "title": record.get("title") or record["name"],
                "preset": (catalog.preset_for(record) or (None,))[0],
                "auth": (record.get("auth") or {}).get("type") or "none",
                "ready": not need,
                "needs": need or None,
                "next": _sign_in_hint(record["name"], record, need) or None,
                "agents": used.get(record["name"], []),
            }
        )
    if raw_json:
        typer.echo(json.dumps({"ok": True, "connectors": rows}, indent=2))
        return
    console = _console()
    if not rows:
        console.print(
            "No connectors yet. Add one, e.g. [cyan]memorizz connectors add notion[/cyan]."
        )
        console.print("[dim]Ready-made: " + ", ".join(catalog.PRESETS) + ".[/dim]")
    else:
        from rich.table import Table

        table = Table(title="Connectors", title_justify="left")
        for heading in ("Name", "Service", "Status", "Agents", "Next"):
            table.add_column(heading)
        for row in rows:
            state = (
                "[green]ready[/green]"
                if row["ready"]
                else f"[yellow]needs {escape(row['needs'])}[/yellow]"
            )
            table.add_row(
                row["name"],
                escape(row["title"]),
                state,
                escape(", ".join(row["agents"])) or "[dim]none[/dim]",
                escape(row["next"] or ""),
            )
        console.print(table)
    if own:
        console.print(
            f"[dim]{own} agent{'s have' if own != 1 else ' has'} connections of "
            "their own; `memorizz connectors adopt` (or opening Connectors in "
            "the UI) moves them here.[/dim]"
        )


@connectors_app.command("presets")
def list_presets():
    """The ready-made connectors and what each needs from you."""
    from rich.table import Table

    table = Table(title="Ready-made connectors", title_justify="left")
    for heading in ("Key", "Service", "Needs", "Description"):
        table.add_column(heading)
    for row in catalog.presets():
        if row["auth"] == "bearer":
            needs = row.get("token") or "a token"
        elif row["needs_client"]:
            needs = f"your {row.get('client') or 'OAuth client'}"
        else:
            needs = "sign-in only"
        table.add_row(
            row["key"], row["title"], escape(needs), escape(row["description"])
        )
    _console().print(table)


def _pairs(values: List[str], label: str) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for item in values:
        if "=" not in item:
            raise typer.BadParameter(f"{label} values must be KEY=VALUE")
        key, value = item.split("=", 1)
        result[key.strip()] = value
    return result


@connectors_app.command("add")
def add_connector(
    service: str = typer.Argument(
        ...,
        help="A ready-made connector (see `memorizz connectors presets`) or a name for your own.",
    ),
    name: Optional[str] = typer.Option(
        None, "--name", help="Connector name (defaults to the service's)."
    ),
    title: Optional[str] = typer.Option(None, "--title", help="Display name."),
    client_id: Optional[str] = typer.Option(
        None, "--client-id", help="Your app's OAuth client ID."
    ),
    client_secret: Optional[str] = typer.Option(
        None,
        "--client-secret",
        help="Your app's OAuth client secret (encrypted at rest).",
    ),
    token: Optional[str] = typer.Option(
        None, "--token", help="API token (encrypted at rest)."
    ),
    url: Optional[str] = typer.Option(None, "--url", help="Your own server's URL."),
    transport: str = typer.Option("streamable_http", "--transport", "-t"),
    command: Optional[str] = typer.Option(
        None, "--command", help="Local server command (stdio)."
    ),
    arg: Optional[List[str]] = typer.Option(
        None, "--arg", help="Repeat for each stdio argument."
    ),
    env: Optional[List[str]] = typer.Option(
        None, "--env", help="Encrypted KEY=VALUE; repeatable."
    ),
    header: Optional[List[str]] = typer.Option(
        None, "--header", help="Encrypted KEY=VALUE; repeatable."
    ),
    auth: Optional[str] = typer.Option(
        None, "--auth", help="none, bearer or oauth (your own server)."
    ),
    scope: Optional[List[str]] = typer.Option(
        None, "--scope", help="OAuth scope; repeatable."
    ),
    allow_private_network: bool = typer.Option(False, "--allow-private-network"),
    timeout: float = typer.Option(30.0, "--timeout", min=1.0),
    agent: Optional[str] = typer.Option(
        None,
        "--agent",
        help="Switch it on for this agent (name or ID) instead of this terminal's.",
    ),
    enable: bool = typer.Option(
        True, "--enable/--no-enable", help="Switch it on for the agent."
    ),
):
    """Connect a service for the whole account (or update its client or token)."""
    try:
        key: Optional[str] = catalog.preset_key(service)
    except ValueError:
        key = None
    if key is not None and not (url or command):
        config = catalog.preset_config(
            key,
            name=name,
            client_id=client_id,
            client_secret=client_secret,
            token=token,
        )
        if scope and config["auth"].get("type") == "oauth":
            config["auth"]["scopes"] = list(scope)
        existing = connectors.get(config["connector"])
        if existing and not client_id and config["auth"].get("type") == "oauth":
            kept = (existing.get("auth") or {}).get("client_id")
            if kept:
                config["auth"]["client_id"] = kept
        connector_name = config["connector"]
        display = title or config["title"]
    else:
        if not (url or command):
            _fail(
                f"'{service}' isn't a ready-made connector ({', '.join(catalog.PRESETS)}). "
                "For your own server pass --url (or --command for a local one)."
            )
        connector_name = name or service
        kind = (
            auth or ("bearer" if token else "oauth" if client_id else "none")
        ).lower()
        if kind not in {"none", "bearer", "oauth"}:
            raise typer.BadParameter("--auth must be none, bearer or oauth")
        auth_config: Dict[str, Any] = {"type": kind}
        if kind == "oauth":
            auth_config.update(
                redirect_uri=catalog.DEFAULT_REDIRECT_URI,
                scopes=list(scope or []),
                client_id=client_id,
                client_secret=client_secret,
            )
        elif token:
            auth_config["token"] = token
        config = {
            "name": connector_name,
            "transport": "stdio" if command else transport,
            "timeout": timeout,
            "allow_private_network": allow_private_network,
            "auth": auth_config,
        }
        if command:
            config.update(
                command=command,
                args=list(arg or []),
                env=_pairs(list(env or []), "--env"),
            )
        else:
            config.update(url=url, headers=_pairs(list(header or []), "--header"))
        display = title or connector_name
    try:
        record = connectors.save(
            {k: v for k, v in config.items() if k != "connector"},
            title=display,
            preset=key if key is not None and not (url or command) else None,
        )
    except Exception as exc:
        _fail(f"Could not save {display}: {exc}")
    console = _console()
    console.print(
        f"[green]Connected[/green] {escape(record['title'])} as "
        f"[cyan]{record['name']}[/cyan] for your account."
    )
    if enable:
        with _Agents() as agents:
            owner, changed = _set_enabled(agents, agent, record["name"], True)
            label = _agent_label(agents, owner)
        if changed:
            console.print(f"Switched it on for {escape(label)}.")
    status = (
        connectors.manager().connection_status(record["name"]).get("servers") or [{}]
    )[0]
    need = _needs(record, status)
    if need:
        console.print(
            f"Next: [cyan]{_sign_in_hint(record['name'], record, need)}[/cyan]"
        )
        if key and need not in ("sign-in", "a token"):
            preset = catalog.PRESETS[key]
            console.print(f"[dim]{escape(preset['setup'])}[/dim]")
            console.print(f"[dim]Redirect URI: {catalog.DEFAULT_REDIRECT_URI}[/dim]")


@connectors_app.command("login")
def login(
    name: str = typer.Argument(...),
    no_browser: bool = typer.Option(False, "--no-browser"),
):
    """Sign in once; every agent that uses the connector shares the sign-in."""
    from .connect import sign_in

    record = _require(name)
    result = sign_in(
        connectors.manager(),
        name,
        _console(),
        title=record.get("title") or name,
        open_browser=not no_browser,
    )
    if result.get("ok"):
        listed = connectors.manager().list_tools(name)
        count = len(listed.get("tools") or []) if listed.get("ok") else None
        _console().print(
            f"[green]Signed in to {escape(record.get('title') or name)}[/green]"
            + (f" · {count} tools" if count is not None else "")
        )
        return
    _fail(
        f"Sign-in did not finish: {result.get('error') or result.get('message') or 'unknown error'}"
    )


@connectors_app.command("logout")
def logout(name: str = typer.Argument(...)):
    """Sign out; every agent that uses it loses access until you sign in again."""
    _require(name)
    signed_out = connectors.sign_out(name)
    _console().print(
        f"Signed out of {name}." if signed_out else f"{name} wasn't signed in."
    )


@connectors_app.command("test")
def test(name: str = typer.Argument(...)):
    """Connect, list the tools and report how long it took."""
    _require(name)
    result = connectors.manager().test_connection(name)
    typer.echo(json.dumps(result, indent=2, default=str))
    if not result.get("ok"):
        raise typer.Exit(1)


@connectors_app.command("enable")
def enable_connector(
    name: str = typer.Argument(...),
    agent: Optional[str] = typer.Option(
        None, "--agent", help="Agent name or ID; defaults to this terminal's."
    ),
):
    """Switch a connector on for an agent."""
    _require(name)
    with _Agents() as agents:
        owner, changed = _set_enabled(agents, agent, name, True)
        label = _agent_label(agents, owner)
    label = escape(label)
    _console().print(
        f"{name} is on for {label}."
        if changed
        else f"{name} was already on for {label}."
    )


@connectors_app.command("disable")
def disable_connector(
    name: str = typer.Argument(...),
    agent: Optional[str] = typer.Option(
        None, "--agent", help="Agent name or ID; defaults to this terminal's."
    ),
):
    """Switch a connector off for an agent; its sign-in stays for the others."""
    _require(name)
    with _Agents() as agents:
        owner, changed = _set_enabled(agents, agent, name, False)
        label = _agent_label(agents, owner)
    label = escape(label)
    _console().print(
        f"{name} is off for {label}." if changed else f"{name} wasn't on for {label}."
    )


@connectors_app.command("remove")
def remove_connector(
    name: str = typer.Argument(...),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask."),
):
    """Remove a connector from every agent and delete its sign-in."""
    _require(name)
    with _Agents() as agents:
        users = [
            record
            for record in agents.records
            if name in connectors.enabled_on(agents.servers(record))
        ]
        if users and not yes:
            names = ", ".join(
                str(getattr(r, "name", None) or r.agent_id) for r in users
            )
            if not typer.confirm(
                f"{names} will lose {name}. Remove it?", default=False
            ):
                raise typer.Exit(1)
        for record in users:
            agents.save(record, connectors.disable(agents.servers(record), name))
    owner = mcp_config.current_owner_id()
    servers = mcp_config.load_servers(owner)
    if name in connectors.enabled_on(servers):
        mcp_config.save_servers(connectors.disable(servers, name), owner)
    connectors.delete(name)
    _console().print(f"[green]Removed[/green] {name}.")


@connectors_app.command("adopt")
def adopt():
    """Move connections agents made on their own into connectors.

    The UI does this when the Connectors page opens. An agent signed in
    separately to the same service gets its own connector, which you can
    merge later on the page.
    """
    from ..mcp.credentials import EncryptedFileCredentialStore

    store = EncryptedFileCredentialStore()
    moved = 0
    with _Agents() as agents:
        if agents.provider is None:
            raise typer.Exit(1)
        for record in list(agents.records):
            servers = agents.servers(record)
            if not any(not server.get("connector") for server in servers):
                continue
            label = str(getattr(record, "name", None) or record.agent_id)
            try:
                updated, stale = connectors.adopt(
                    str(record.agent_id),
                    servers,
                    agent_name=label,
                    credential_store=store,
                )
                if updated == servers:
                    continue
                agents.save(record, updated)
                for ref in stale:
                    store.delete(ref)
                moved += 1
                _console().print(f"Moved {escape(label)}'s connections.")
            except Exception as exc:
                _console(stderr=True).print(
                    f"[yellow]Kept {escape(label)}'s own connections:[/yellow] "
                    f"{escape(str(exc))}"
                )
    _console().print(f"{moved} agent{'s' if moved != 1 else ''} moved to connectors.")


__all__ = ["connectors_app"]
