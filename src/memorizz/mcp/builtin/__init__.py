# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Connectors MemoRizz runs itself, for services with no MCP server.

A built-in connector is an MCP server built in-process (``transport =
"builtin"``) over the service's own API. It signs in with plain OAuth 2.0
(see :mod:`.oauth2`) and keeps its tokens in the connector's encrypted
credential record, so the rest of MemoRizz treats it like any MCP server:
tool listings, approvals for changes, the audit log and the Connectors page.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from ..errors import MCPAuthorizationRequired, MCPConfigurationError
from . import linkedin, oauth2

if TYPE_CHECKING:  # pragma: no cover
    from ..credentials import CredentialStore
    from ..models import MCPServerConfig


@dataclass(frozen=True)
class BuiltinSpec:
    key: str
    title: str
    oauth: oauth2.OAuthEndpoints
    build: Callable[["BuiltinContext"], Any]


SPECS: Dict[str, BuiltinSpec] = {
    "linkedin": BuiltinSpec(
        key="linkedin",
        title="LinkedIn",
        oauth=linkedin.ENDPOINTS,
        build=linkedin.build,
    ),
}


def spec(key: Any) -> BuiltinSpec:
    found = SPECS.get(str(key or "").strip().lower())
    if found is None:
        raise MCPConfigurationError(
            f"Unknown built-in connector '{key}'. Use one of: {', '.join(SPECS)}"
        )
    return found


@dataclass
class BuiltinContext:
    """What a built-in server's tools need: a token and a place for notes."""

    server: "MCPServerConfig"
    store: "CredentialStore"
    spec: BuiltinSpec

    @property
    def credential_ref(self) -> str:
        return str(self.server.auth.credential_ref)

    def access_token(self) -> str:
        return oauth2.access_token(
            self.spec.oauth,
            self.store,
            self.credential_ref,
            client_id=str(self.server.auth.client_id or ""),
            service=self.spec.title,
        )

    def note_lapsed(self) -> None:
        oauth2.note_lapsed(self.store, self.credential_ref)

    def recall(self, key: str) -> Any:
        return (self.store.get(self.credential_ref).get("builtin_state") or {}).get(key)

    def remember(self, values: Dict[str, Any]) -> None:
        state = dict(self.store.get(self.credential_ref).get("builtin_state") or {})
        if all(state.get(key) == value for key, value in values.items()):
            return
        state.update(values)
        self.store.update(self.credential_ref, {"builtin_state": state})


def build_server(server: "MCPServerConfig", store: "CredentialStore"):
    """The in-process MCP server for a built-in connector."""
    found = spec(server.builtin)
    if not server.auth.credential_ref:
        raise MCPConfigurationError(
            f"Built-in connector '{server.name}' has no credential reference"
        )
    return found.build(BuiltinContext(server=server, store=store, spec=found))


def sign_in_problem(server: "MCPServerConfig", record: Dict[str, Any]) -> Optional[str]:
    """Why a built-in connector can't be used yet, or ``None``."""
    if server.auth.type != "oauth":
        return None
    title = spec(server.builtin).title
    if not server.auth.client_id:
        return f"{title} needs your app's client ID before it can sign in"
    tokens = record.get("oauth_tokens")
    if not tokens:
        return f"{title} must be signed in before use"
    if record.get("sign_in_lapsed_at") or oauth2.expired(tokens):
        return f"The {title} sign-in has expired; sign in again"
    return None


def _client_details(server: "MCPServerConfig") -> tuple:
    found = spec(server.builtin)
    client_id = str(server.auth.client_id or "").strip()
    if not client_id:
        raise MCPAuthorizationRequired(
            f"{found.title} needs your app's client ID before it can sign in",
            server.name,
        )
    redirect_uri = str(server.auth.redirect_uri or "").strip()
    if not redirect_uri:
        raise MCPAuthorizationRequired(
            f"{found.title} needs a redirect URI before it can sign in", server.name
        )
    return found, client_id, redirect_uri


def begin_sign_in(server: "MCPServerConfig") -> tuple:
    """``(authorization request, finish)`` for a built-in connector's sign-in.

    ``finish(store, code)`` exchanges the code the browser came back with.
    """
    found, client_id, redirect_uri = _client_details(server)
    request = oauth2.authorization_request(
        found.oauth,
        client_id=client_id,
        redirect_uri=redirect_uri,
        scopes=server.auth.scopes or found.oauth.scopes,
    )

    def finish(store: "CredentialStore", code: str) -> Dict[str, Any]:
        oauth2.complete(
            found.oauth,
            store,
            str(server.auth.credential_ref),
            client_id=client_id,
            redirect_uri=redirect_uri,
            code=code,
            verifier=request.verifier,
        )
        return {"ok": True, "server_name": server.name}

    return request, finish


__all__ = [
    "BuiltinContext",
    "BuiltinSpec",
    "SPECS",
    "begin_sign_in",
    "build_server",
    "sign_in_problem",
    "spec",
]
