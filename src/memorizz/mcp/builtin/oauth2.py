# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Plain OAuth 2.0 sign-in for built-in connectors.

Remote MCP servers sign in through the MCP SDK, which discovers everything
from the server. A built-in connector talks to a service's own API instead
(LinkedIn's, say), so it names the service's authorize and token endpoints
itself and signs in with the authorization-code flow here. Tokens live in the
connector's encrypted credential record, as an MCP server's do.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional, Sequence, Tuple
from urllib.parse import urlencode

import requests

from ..credentials import CredentialStore
from ..errors import MCPAuthorizationRequired, MCPConfigurationError

# Refresh (or call the sign-in expired) this long before a token runs out.
EXPIRY_MARGIN_SECONDS = 60
TOKEN_TIMEOUT_SECONDS = 20


@dataclass(frozen=True)
class OAuthEndpoints:
    authorize_url: str
    token_url: str
    scopes: Tuple[str, ...]
    # How the client proves itself at the token endpoint.
    client_auth: Literal[
        "client_secret_post", "client_secret_basic", "none"
    ] = "client_secret_post"
    pkce: bool = False
    extra_authorize_params: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class AuthorizationRequest:
    url: str
    state: str
    verifier: Optional[str]


def authorization_request(
    endpoints: OAuthEndpoints,
    *,
    client_id: str,
    redirect_uri: str,
    scopes: Sequence[str] = (),
) -> AuthorizationRequest:
    """The URL to send the person to, with a fresh state (and PKCE verifier)."""
    state = secrets.token_urlsafe(24)
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "scope": " ".join(scopes or endpoints.scopes),
        **endpoints.extra_authorize_params,
    }
    verifier = None
    if endpoints.pkce:
        verifier = secrets.token_urlsafe(48)
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        params.update({"code_challenge": challenge, "code_challenge_method": "S256"})
    return AuthorizationRequest(
        url=f"{endpoints.authorize_url}?{urlencode(params)}",
        state=state,
        verifier=verifier,
    )


def _token_request(
    endpoints: OAuthEndpoints,
    data: Dict[str, str],
    *,
    client_id: str,
    client_secret: Optional[str],
) -> Dict[str, Any]:
    auth = None
    body = dict(data)
    if endpoints.client_auth == "client_secret_basic" and client_secret:
        auth = (client_id, client_secret)
    else:
        body["client_id"] = client_id
        if client_secret and endpoints.client_auth != "none":
            body["client_secret"] = client_secret
    try:
        response = requests.post(
            endpoints.token_url,
            data=body,
            auth=auth,
            headers={"Accept": "application/json"},
            timeout=TOKEN_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise MCPAuthorizationRequired(
            f"Could not reach the sign-in service: {type(exc).__name__}"
        ) from exc
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if response.status_code >= 400 or not payload.get("access_token"):
        reason = (
            payload.get("error_description")
            or payload.get("error")
            or f"HTTP {response.status_code}"
        )
        raise MCPAuthorizationRequired(f"Sign-in was refused: {reason}")
    return payload


def _stored_tokens(payload: Dict[str, Any], previous: Dict[str, Any]) -> Dict[str, Any]:
    tokens = {
        key: payload[key]
        for key in (
            "access_token",
            "token_type",
            "refresh_token",
            "scope",
            "expires_in",
            "refresh_token_expires_in",
        )
        if payload.get(key) is not None
    }
    # A refresh may not return a new refresh token; keep the one we have.
    if not tokens.get("refresh_token") and previous.get("refresh_token"):
        tokens["refresh_token"] = previous["refresh_token"]
    expires_in = payload.get("expires_in")
    if isinstance(expires_in, (int, float)) and expires_in > 0:
        tokens["expires_at"] = int(time.time() + float(expires_in))
    return tokens


def complete(
    endpoints: OAuthEndpoints,
    store: CredentialStore,
    credential_ref: str,
    *,
    client_id: str,
    redirect_uri: str,
    code: str,
    verifier: Optional[str] = None,
) -> Dict[str, Any]:
    """Exchange the authorization code and store the tokens."""
    record = store.get(credential_ref)
    data = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri,
    }
    if verifier:
        data["code_verifier"] = verifier
    payload = _token_request(
        endpoints,
        data,
        client_id=client_id,
        client_secret=record.get("oauth_client_secret"),
    )
    tokens = _stored_tokens(payload, {})
    store.update(credential_ref, {"oauth_tokens": tokens, "sign_in_lapsed_at": None})
    return tokens


def expired(tokens: Any, *, now: Optional[float] = None) -> bool:
    """Whether stored tokens have run out with no way to refresh them."""
    if not isinstance(tokens, dict) or not tokens.get("access_token"):
        return True
    expires_at = tokens.get("expires_at")
    if not isinstance(expires_at, (int, float)):
        return False
    running_out = (now or time.time()) >= expires_at - EXPIRY_MARGIN_SECONDS
    return running_out and not tokens.get("refresh_token")


def access_token(
    endpoints: OAuthEndpoints,
    store: CredentialStore,
    credential_ref: str,
    *,
    client_id: str,
    service: str,
) -> str:
    """A current access token, refreshed when it is about to run out."""
    record = store.get(credential_ref)
    tokens = record.get("oauth_tokens") or {}
    if not tokens.get("access_token") or record.get("sign_in_lapsed_at"):
        raise MCPAuthorizationRequired(
            f"{service} isn't signed in. Sign in on the Connectors page or with "
            "/connect."
        )
    expires_at = tokens.get("expires_at")
    if (
        isinstance(expires_at, (int, float))
        and time.time() >= expires_at - EXPIRY_MARGIN_SECONDS
    ):
        if not tokens.get("refresh_token"):
            note_lapsed(store, credential_ref)
            raise MCPAuthorizationRequired(
                f"The {service} sign-in has expired. Sign in again on the "
                "Connectors page or with /connect."
            )
        try:
            payload = _token_request(
                endpoints,
                {
                    "grant_type": "refresh_token",
                    "refresh_token": tokens["refresh_token"],
                },
                client_id=client_id,
                client_secret=record.get("oauth_client_secret"),
            )
        except MCPAuthorizationRequired:
            note_lapsed(store, credential_ref)
            raise
        tokens = _stored_tokens(payload, tokens)
        store.update(credential_ref, {"oauth_tokens": tokens})
    return str(tokens["access_token"])


def note_lapsed(store: CredentialStore, credential_ref: str) -> None:
    """Record that the service refused the saved sign-in."""
    from datetime import datetime, timezone

    try:
        record = store.get(credential_ref)
        if record.get("oauth_tokens") and not record.get("sign_in_lapsed_at"):
            store.update(
                credential_ref,
                {"sign_in_lapsed_at": datetime.now(timezone.utc).isoformat()},
            )
    except MCPConfigurationError:
        pass


__all__ = [
    "AuthorizationRequest",
    "OAuthEndpoints",
    "access_token",
    "authorization_request",
    "complete",
    "expired",
    "note_lapsed",
]
