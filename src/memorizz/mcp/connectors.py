# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Connectors: services you connect once and switch on for any agent.

A connector is an MCP server with its own sign-in, kept for the whole
account rather than for one agent. Its configuration (no secrets) lives in
``~/.memorizz/connectors.json`` and its credentials in the encrypted store
under ``connector:<name>``. An agent switches a connector on with an entry in
its ``mcp_servers`` that names it::

    {"name": "notion", "connector": "notion", "require_approval": True}

The agent's entry keeps only the agent's own choices: which tools it may use
and whether changes wait for approval. Where the server is and how it signs
in come from the connector, so one sign-in serves every agent and signing out
signs every agent out.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from .._env_io import memorizz_home
from .credentials import CredentialStore, EncryptedFileCredentialStore
from .errors import MCPConfigurationError
from .models import MCPServerConfig, valid_name

logger = logging.getLogger(__name__)

# The owner of account-level operations (sign-in, tests, tool listings).
OWNER_ID = "_connectors"

# Where the server is and how it signs in: the connector's.
CONNECTION_FIELDS = (
    "transport",
    "url",
    "command",
    "args",
    "cwd",
    "builtin",
    "env_keys",
    "header_names",
    "timeout",
    "connect_timeout",
    "max_retries",
    "max_result_bytes",
    "allow_private_network",
    "auth",
)
# What the agent may do with it: the agent's.
AGENT_FIELDS = (
    "name",
    "connector",
    "enabled",
    "allowed_tools",
    "blocked_tools",
    "read_only_tools",
    "mutation_tools",
    "require_approval",
)
# Secret values a configuration may carry inline; the manager moves them into
# the encrypted store.
_SECRET_FIELDS = ("env", "headers", "bearer_token")
_AUTH_SECRET_FIELDS = ("token", "bearer_token", "client_secret", "tokens")
# Credential fields that make up a sign-in (not the OAuth client).
SIGN_IN_FIELDS = ("oauth_tokens", "bearer_token", "sign_in_lapsed_at")

_thread_lock = threading.RLock()


def credential_ref(name: str) -> str:
    """Where a connector's credentials live in the encrypted store."""
    return f"connector:{name}"


def registry_path() -> Path:
    return memorizz_home() / "connectors.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _locked() -> Iterator[None]:
    """Serialize changes to the registry across threads and processes."""
    path = registry_path()
    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _thread_lock:
        handle = lock_path.open("a+b")
        try:
            try:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            except (ImportError, OSError):
                pass
            yield
        finally:
            try:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except (ImportError, OSError):
                pass
            handle.close()


def _read() -> List[Dict[str, Any]]:
    path = registry_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as exc:
        raise MCPConfigurationError(
            f"Could not read the connectors at {path}: {exc}"
        ) from exc
    rows = data.get("connectors") if isinstance(data, dict) else None
    return [
        dict(row)
        for row in rows or []
        if isinstance(row, dict) and valid_name(row.get("name"))
    ]


def _write(rows: List[Dict[str, Any]]) -> None:
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    payload = json.dumps({"version": 1, "connectors": rows}, indent=2) + "\n"
    descriptor = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(descriptor, payload.encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temporary, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def load() -> List[Dict[str, Any]]:
    """Every connector, in the order they were added."""
    return _read()


def get(name: Any) -> Optional[Dict[str, Any]]:
    key = str(name or "").strip()
    return next((row for row in _read() if row["name"] == key), None)


def _store(credential_store: Optional[CredentialStore]) -> CredentialStore:
    return credential_store or EncryptedFileCredentialStore()


def server_config(record: Dict[str, Any]) -> Dict[str, Any]:
    """A connector as a server configuration for account-level operations."""
    config: Dict[str, Any] = {"name": record["name"], "require_approval": True}
    for key in CONNECTION_FIELDS:
        if key in record:
            config[key] = copy.deepcopy(record[key])
    auth = dict(config.get("auth") or {})
    auth["credential_ref"] = credential_ref(record["name"])
    config["auth"] = auth
    return config


def _auth_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, str):
        return {"type": value}
    return dict(value) if isinstance(value, dict) else {}


def save(
    config: Dict[str, Any],
    *,
    title: Optional[str] = None,
    preset: Optional[str] = None,
    credential_store: Optional[CredentialStore] = None,
) -> Dict[str, Any]:
    """Create or update a connector from a server configuration.

    Secrets in ``config`` (a token, an OAuth client secret, environment or
    header values) go straight to the encrypted store; the registry keeps
    only their names.
    """
    from .manager import MCPClientManager

    name = str(config.get("name") or "").strip()
    if not valid_name(name):
        raise MCPConfigurationError(
            f"'{name}' is not a valid connector name: use letters, numbers, "
            "'.', '_' or '-'"
        )
    raw = {
        key: copy.deepcopy(value)
        for key, value in config.items()
        if key in CONNECTION_FIELDS or key in _SECRET_FIELDS
    }
    raw["name"] = name
    auth = _auth_dict(raw.get("auth"))
    auth["credential_ref"] = credential_ref(name)
    raw["auth"] = auth
    manager = MCPClientManager(owner_id=OWNER_ID, credential_store=credential_store)
    public = manager.upsert_server(raw)
    with _locked():
        rows = _read()
        existing = next((row for row in rows if row["name"] == name), None) or {}
        record: Dict[str, Any] = {
            "name": name,
            "title": str(
                title or existing.get("title") or config.get("title") or name
            ).strip(),
        }
        preset_key = preset or existing.get("preset") or config.get("preset")
        if preset_key:
            record["preset"] = str(preset_key)
        for key in CONNECTION_FIELDS:
            if key in public:
                record[key] = copy.deepcopy(public[key])
        record_auth = dict(record.get("auth") or {})
        record_auth.pop("credential_ref", None)
        record["auth"] = record_auth
        record["created_at"] = existing.get("created_at") or _now()
        record["updated_at"] = _now()
        if existing:
            rows = [record if row["name"] == name else row for row in rows]
        else:
            rows.append(record)
        _write(rows)
    return record


def delete(name: str, *, credential_store: Optional[CredentialStore] = None) -> bool:
    """Remove a connector and its credentials. Agents using it lose it."""
    key = str(name or "").strip()
    with _locked():
        rows = _read()
        kept = [row for row in rows if row["name"] != key]
        if len(kept) == len(rows):
            return False
        _write(kept)
    _store(credential_store).delete(credential_ref(key))
    _forget_tool_listing(key)
    return True


def signed_in(record: Dict[str, Any]) -> bool:
    """Whether a credential record holds a sign-in the server has not refused."""
    if record.get("bearer_token"):
        return True
    return bool(record.get("oauth_tokens")) and not record.get("sign_in_lapsed_at")


def sign_out(name: str, *, credential_store: Optional[CredentialStore] = None) -> bool:
    """Forget a connector's sign-in, keeping its OAuth client for next time."""
    store = _store(credential_store)
    ref = credential_ref(name)
    record = store.get(ref)
    if not record:
        return False
    had = bool(record.get("oauth_tokens") or record.get("bearer_token"))
    store.update(ref, {field: None for field in SIGN_IN_FIELDS})
    return had


def manager(credential_store: Optional[CredentialStore] = None):
    """One manager over every connector: sign-in, tests and tool listings.

    A connector that no longer validates (say, one written by a newer
    version) is left out rather than hiding the rest.
    """
    from .manager import MCPClientManager

    servers = []
    for record in load():
        config = server_config(record)
        try:
            MCPServerConfig.model_validate(config)
        except Exception as exc:
            logger.warning("Skipping connector %s: %s", record.get("name"), exc)
            continue
        servers.append(config)
    return MCPClientManager(
        owner_id=OWNER_ID, servers=servers, credential_store=credential_store
    )


# ------------------------------------------------------------------ agents


def _carries_secrets(raw: Dict[str, Any]) -> bool:
    auth = raw.get("auth") if isinstance(raw.get("auth"), dict) else {}
    return any(raw.get(key) for key in _SECRET_FIELDS) or any(
        auth.get(key) for key in _AUTH_SECRET_FIELDS
    )


def _has_location(raw: Dict[str, Any]) -> bool:
    return bool(raw.get("url") or raw.get("command") or raw.get("builtin"))


def resolve(
    raw: Dict[str, Any], *, credential_store: Optional[CredentialStore] = None
) -> Dict[str, Any]:
    """An agent's entry for a connector, completed from the connector.

    A connector the registry doesn't know yet is created from the entry (as
    when a preset is first attached to an agent). Secrets or a new OAuth
    client in the entry update the connector, so every agent gets them.
    """
    name = str(raw.get("connector") or "").strip()
    if not valid_name(name):
        raise MCPConfigurationError(f"'{name}' is not a valid connector name")
    record = get(name)
    auth = _auth_dict(raw.get("auth"))
    client_id = str(auth.get("client_id") or "").strip()
    new_client = bool(
        record is not None
        and client_id
        and client_id != str((record.get("auth") or {}).get("client_id") or "")
    )
    if record is None:
        if not _has_location(raw):
            raise MCPConfigurationError(
                f"Unknown connector '{name}'. Connect it first, on the UI's "
                f"Connectors page or with `memorizz connectors add {name}`.",
                server_name=str(raw.get("name") or name),
            )
        record = save(
            {**raw, "name": name},
            title=raw.get("title"),
            preset=raw.get("preset"),
            credential_store=credential_store,
        )
    elif new_client or _carries_secrets(raw):
        update = server_config(record)
        for key in _SECRET_FIELDS:
            if raw.get(key):
                update[key] = copy.deepcopy(raw[key])
        update_auth = dict(update.get("auth") or {})
        for key in _AUTH_SECRET_FIELDS:
            if auth.get(key):
                update_auth[key] = copy.deepcopy(auth[key])
        if new_client:
            update_auth["client_id"] = client_id
            for key in ("redirect_uri", "scopes", "token_endpoint_auth_method"):
                if auth.get(key):
                    update_auth[key] = copy.deepcopy(auth[key])
        update["auth"] = update_auth
        record = save(update, credential_store=credential_store)
    entry = {key: copy.deepcopy(raw[key]) for key in AGENT_FIELDS if key in raw}
    entry["name"] = str(raw.get("name") or name).strip()
    entry["connector"] = name
    for key in CONNECTION_FIELDS:
        if key in record:
            entry[key] = copy.deepcopy(record[key])
    entry["auth"] = {
        **(record.get("auth") or {}),
        "credential_ref": credential_ref(name),
    }
    return entry


def enabled_on(servers: Iterable[Dict[str, Any]]) -> Dict[str, str]:
    """``{connector: server name}`` for the connectors an agent has on."""
    return {
        str(server["connector"]): str(server.get("name") or server["connector"])
        for server in servers or []
        if isinstance(server, dict) and server.get("connector")
    }


def enable(
    servers: Iterable[Dict[str, Any]],
    name: str,
    *,
    policy: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """An agent's servers with connector ``name`` switched on."""
    if get(name) is None:
        raise MCPConfigurationError(f"Unknown connector '{name}'")
    current = [dict(server) for server in servers or [] if isinstance(server, dict)]
    if name in enabled_on(current):
        return current
    taken = {str(server.get("name")) for server in current}
    server_name, number = name, 2
    while server_name in taken:
        server_name, number = f"{name}-{number}", number + 1
    entry: Dict[str, Any] = {
        "name": server_name,
        "connector": name,
        "require_approval": True,
    }
    for key, value in (policy or {}).items():
        if key in AGENT_FIELDS and key not in ("name", "connector"):
            entry[key] = value
    return [*current, entry]


def with_connectors(
    servers: Iterable[Dict[str, Any]], choices: Iterable[Any]
) -> List[Dict[str, Any]]:
    """``servers`` plus the connectors in ``choices`` switched on.

    Each choice is a connector name, or a dict with ``connector`` (or
    ``name``) and the agent's own policy: ``allowed_tools``,
    ``blocked_tools``, ``require_approval`` and so on.
    """
    current = [dict(server) for server in servers or [] if isinstance(server, dict)]
    for choice in choices or []:
        if isinstance(choice, str):
            name, policy = choice, None
        elif isinstance(choice, dict):
            name = str(choice.get("connector") or choice.get("name") or "")
            policy = {k: v for k, v in choice.items() if k not in ("connector", "name")}
        else:
            raise MCPConfigurationError(
                "Each connector must be a name or a dict with 'connector'"
            )
        if get(name) is None:
            raise MCPConfigurationError(
                f"Unknown connector '{name}'. Connect it first, on the UI's "
                f"Connectors page or with `memorizz connectors add {name}`."
            )
        current = enable(current, name, policy=policy)
    return current


def disable(servers: Iterable[Dict[str, Any]], name: str) -> List[Dict[str, Any]]:
    """An agent's servers with connector ``name`` switched off."""
    return [
        dict(server)
        for server in servers or []
        if isinstance(server, dict) and server.get("connector") != name
    ]


def repoint(
    servers: Iterable[Dict[str, Any]], source: str, target: str
) -> Tuple[List[Dict[str, Any]], bool]:
    """Move an agent from connector ``source`` to ``target`` (a merge).

    The agent's server keeps its name, so its tools keep theirs. If the agent
    already has ``target`` on, the ``source`` entry is dropped.
    """
    current = [dict(server) for server in servers or [] if isinstance(server, dict)]
    has_target = target in enabled_on(current)
    changed = False
    result = []
    for server in current:
        if server.get("connector") != source:
            result.append(server)
            continue
        changed = True
        if has_target:
            continue
        entry = {key: server[key] for key in AGENT_FIELDS if key in server}
        entry["connector"] = target
        result.append(entry)
        has_target = True
    return result, changed


# --------------------------------------------------------------- adoption


def _location(config: MCPServerConfig) -> Tuple[Any, ...]:
    return (
        config.transport,
        (config.url or "").rstrip("/"),
        config.command,
        tuple(config.args),
        config.builtin,
        config.auth.type,
        config.auth.client_id or None,
    )


def _same_sign_in(first: Dict[str, Any], second: Dict[str, Any]) -> bool:
    if first.get("bearer_token") or second.get("bearer_token"):
        return first.get("bearer_token") == second.get("bearer_token")
    one = first.get("oauth_tokens") or {}
    two = second.get("oauth_tokens") or {}
    return any(
        one.get(key) and one.get(key) == two.get(key)
        for key in ("refresh_token", "access_token")
    )


def _free_name(base: str, taken: Iterable[str]) -> str:
    used = set(taken)
    name, number = base, 2
    while name in used:
        name, number = f"{base}-{number}", number + 1
    return name


def _preset_for(config: MCPServerConfig) -> Optional[Tuple[str, Dict[str, Any]]]:
    from . import catalog

    return catalog.preset_for(config.public_dict())


def adopt(
    owner_id: str,
    servers: Iterable[Dict[str, Any]],
    *,
    agent_name: Optional[str] = None,
    credential_store: Optional[CredentialStore] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Turn the connections an agent set up on its own into connectors.

    Each one uses the connector that already reaches the same server, or
    becomes a new connector. Its sign-in moves with it, except when that
    connector is already signed in with a different sign-in: the agent then
    gets a connector of its own, so it is never switched to another account
    without being asked. The agent's server keeps its name.

    Returns the agent's new servers and the credential references it no
    longer uses. Delete those only after the servers are saved.
    """
    from .manager import _safe_ref_part

    store = _store(credential_store)
    current = [server for server in servers or [] if isinstance(server, dict)]
    result: List[Dict[str, Any]] = []
    stale: List[str] = []
    for raw in current:
        if raw.get("connector"):
            result.append(raw)
            continue
        try:
            config = MCPServerConfig.model_validate(raw)
        except Exception:
            result.append(raw)
            continue
        own_ref = config.auth.credential_ref or (
            f"mcp:{_safe_ref_part(owner_id)}:{_safe_ref_part(config.name)}"
        )
        own = store.get(own_ref)
        records = load()
        location = _location(config)
        target = None
        for record in records:
            try:
                candidate = MCPServerConfig.model_validate(server_config(record))
            except Exception:
                continue
            if _location(candidate) == location:
                target = record
                break
        if target is not None:
            shared = store.get(credential_ref(target["name"]))
            if signed_in(own) and signed_in(shared) and not _same_sign_in(own, shared):
                target = None
            elif own and not signed_in(shared):
                # This agent's sign-in (and OAuth client) become the shared one.
                store.set(credential_ref(target["name"]), {**shared, **own})
        if target is None:
            preset = _preset_for(config)
            title = preset[1]["title"] if preset else config.name
            name = _free_name(config.name, (record["name"] for record in records))
            if name != config.name and agent_name:
                title = f"{title} ({agent_name})"
            public = config.public_dict()
            public["name"] = name
            public["auth"] = {
                key: value
                for key, value in (public.get("auth") or {}).items()
                if key != "credential_ref"
            }
            if own:
                store.set(credential_ref(name), dict(own))
            target = save(
                public,
                title=title,
                preset=preset[0] if preset else None,
                credential_store=store,
            )
        entry = {key: copy.deepcopy(raw[key]) for key in AGENT_FIELDS if key in raw}
        entry["name"] = config.name
        entry["connector"] = target["name"]
        result.append(entry)
        if own and own_ref != credential_ref(target["name"]):
            stale.append(own_ref)
    return result, stale


# ----------------------------------------------------------- tool listings


def tool_listing_path() -> Path:
    """Tools last listed for each connector, shared by every agent."""
    return memorizz_home() / "mcp_tools" / f"{OWNER_ID}.json"


def tool_listings() -> Dict[str, Any]:
    """``{connector: {"listed_at", "tools"}}`` as agents last listed them."""
    try:
        data = json.loads(tool_listing_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _forget_tool_listing(name: str) -> None:
    path = tool_listing_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(data, dict) or name not in data:
        return
    data.pop(name, None)
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(data), encoding="utf-8")
        os.replace(temporary, path)
    except OSError as exc:
        logger.debug("Could not forget the tools of connector %s: %s", name, exc)


__all__ = [
    "AGENT_FIELDS",
    "CONNECTION_FIELDS",
    "OWNER_ID",
    "adopt",
    "credential_ref",
    "delete",
    "disable",
    "enable",
    "enabled_on",
    "get",
    "load",
    "manager",
    "registry_path",
    "repoint",
    "resolve",
    "save",
    "server_config",
    "sign_out",
    "signed_in",
    "tool_listing_path",
    "tool_listings",
    "with_connectors",
]
