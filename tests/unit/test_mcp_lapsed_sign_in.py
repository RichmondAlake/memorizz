"""A saved sign-in the server refuses is reported as one that needs renewing."""

from __future__ import annotations

import asyncio
import http.server
import json
import logging
import threading
from types import SimpleNamespace

import pytest

from memorizz.mcp import MCPClientManager
from memorizz.mcp.credentials import MCPOAuthTokenStorage

NOTION = {
    "name": "notion",
    "transport": "streamable_http",
    "url": "https://mcp.notion.com/mcp",
    "auth": {
        "type": "oauth",
        "redirect_uri": "http://127.0.0.1:8765/api/mcp/oauth/callback",
        "tokens": {"access_token": "old-access", "token_type": "Bearer"},
    },
}


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path))
    return MCPClientManager(owner_id="agent-1", servers=[dict(NOTION)])


def _status(manager):
    return manager.connection_status("notion")["servers"][0]


@pytest.mark.unit
def test_a_refused_sign_in_is_no_longer_reported_as_signed_in(manager):
    assert _status(manager)["authenticated"] is True
    server = manager.get_server("notion")

    error = manager._safe_error(RuntimeError("401 Unauthorized"), server)

    assert error.code == "authorization_required"
    # The model is told to stop, not left to try the server's other tools.
    assert "stop calling them" in error.message
    assert "sign in to 'notion'" in error.message
    status = _status(manager)
    assert status["authenticated"] is False
    assert status["state"] == "reauth_required"
    # The tokens are kept: signing in again replaces them.
    assert manager._credential_record(server)["oauth_tokens"]


@pytest.mark.unit
def test_new_tokens_or_an_accepted_request_end_a_lapsed_sign_in(manager):
    server = manager.get_server("notion")
    manager._safe_error(RuntimeError("invalid_grant"), server)
    assert _status(manager)["authenticated"] is False

    manager._record_metric("notion", "tools/call", True)
    assert _status(manager)["authenticated"] is True

    manager._safe_error(RuntimeError("invalid_grant"), server)
    assert _status(manager)["authenticated"] is False
    storage = MCPOAuthTokenStorage(manager.credential_store, server.auth.credential_ref)
    tokens = SimpleNamespace(
        model_dump=lambda **_: {"access_token": "new-access", "token_type": "Bearer"}
    )
    asyncio.run(storage.set_tokens(tokens))
    assert _status(manager)["authenticated"] is True
    assert manager._credential_record(server)["oauth_tokens"]["access_token"] == (
        "new-access"
    )


@pytest.mark.unit
def test_other_failures_and_other_sign_ins_are_left_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path))
    never = {
        **NOTION,
        "auth": {k: v for k, v in NOTION["auth"].items() if k != "tokens"},
    }
    manager = MCPClientManager(owner_id="agent-2", servers=[dict(NOTION)])
    server = manager.get_server("notion")

    assert manager._safe_error(RuntimeError("connection reset"), server).code != (
        "authorization_required"
    )
    assert _status(manager)["authenticated"] is True

    unsigned = MCPClientManager(owner_id="agent-3", servers=[never])
    unsigned._safe_error(RuntimeError("401"), unsigned.get_server("notion"))
    assert "sign_in_lapsed_at" not in unsigned._credential_record(
        unsigned.get_server("notion")
    )


@pytest.mark.unit
def test_the_agent_offers_the_sign_in_when_a_call_is_refused(monkeypatch):
    from memorizz import MemAgent
    from memorizz.memagent import core

    agent = MemAgent(memory_provider=False, auto_register=False)
    try:
        emitted = []
        session = SimpleNamespace(
            emit=lambda kind, **payload: emitted.append((kind, payload))
        )
        monkeypatch.setattr(core, "session_for", lambda _agent: session)
        refused = {
            "ok": False,
            "error_code": "authorization_required",
            "error": "Authorization is required for MCP server 'notion'",
        }
        agent.mcp_manager = SimpleNamespace(call_tool=lambda **_: refused)
        monkeypatch.setattr(
            agent,
            "_capability_state",
            lambda: [
                {
                    "id": "notes",
                    "title": "Notes and docs",
                    "status": "needs_sign_in",
                    "via": "notion",
                },
                {
                    "id": "email",
                    "title": "Email",
                    "status": "needs_sign_in",
                    "via": "gmail",
                },
            ],
        )

        result = agent._invoke_mcp_tool("notion", "notion-fetch", {"id": "x"})

        assert result is refused
        assert emitted == [
            (
                "capability.requested",
                {
                    "capability": "notes",
                    "title": "Notes and docs",
                    "status": "needs_sign_in",
                    "reason": "notion needs signing in again",
                },
            )
        ]
        # A call that worked offers nothing.
        agent.mcp_manager = SimpleNamespace(call_tool=lambda **_: {"ok": True})
        agent._invoke_mcp_tool("notion", "notion-fetch", {"id": "x"})
        assert len(emitted) == 1
    finally:
        agent.close()


class _RefusingServer(http.server.BaseHTTPRequestHandler):
    """An MCP server that refuses the saved token and offers a fresh sign-in."""

    def log_message(self, *args):
        pass

    def _json(self, status, body, headers=None):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        base = f"http://127.0.0.1:{self.server.server_port}"
        if self.path.startswith("/.well-known/oauth-authorization-server"):
            self._json(
                200,
                {
                    "issuer": base,
                    "authorization_endpoint": base + "/authorize",
                    "token_endpoint": base + "/token",
                    "registration_endpoint": base + "/register",
                    "response_types_supported": ["code"],
                    "grant_types_supported": ["authorization_code", "refresh_token"],
                    "code_challenge_methods_supported": ["S256"],
                },
            )
        else:
            self._json(404, {})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/register":
            self._json(201, {**json.loads(body or b"{}"), "client_id": "client-1"})
        else:
            self._json(401, {"error": "invalid_token"}, {"WWW-Authenticate": "Bearer"})


@pytest.mark.unit
def test_a_refused_sign_in_leaves_no_traceback_in_the_terminal(
    tmp_path, monkeypatch, caplog
):
    """The SDK logs "OAuth flow error" with a traceback when a call is made
    without the handlers that open a browser; the CLI printed it mid-answer."""
    pytest.importorskip("mcp")
    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RefusingServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        manager = MCPClientManager(
            owner_id="agent-4",
            servers=[
                {
                    **NOTION,
                    "url": f"http://127.0.0.1:{server.server_port}/mcp",
                    "allow_private_network": True,
                    "max_retries": 0,
                }
            ],
        )
        with caplog.at_level(logging.DEBUG, logger="mcp"):
            result = manager.list_tools("notion")
    finally:
        server.shutdown()
        server.server_close()

    # The call still ends in "sign in again"...
    assert result["ok"] is False
    assert "sign in to 'notion'" in str(result)
    assert manager.connection_status("notion")["servers"][0]["state"] == (
        "reauth_required"
    )
    # ...and nothing about it is logged as an error.
    assert [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.ERROR
    ] == []


@pytest.mark.unit
def test_other_sign_in_failures_are_still_logged(tmp_path, monkeypatch, caplog):
    pytest.importorskip("mcp")
    from mcp.client.auth import oauth2
    from mcp.client.auth.exceptions import OAuthFlowError

    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path))
    manager = MCPClientManager(owner_id="agent-5", servers=[dict(NOTION)])
    manager._oauth_provider(manager.get_server("notion"))

    with caplog.at_level(logging.ERROR, logger="mcp"):
        for message in (
            "No redirect handler provided for authorization code grant",
            "No callback handler provided for authorization code grant",
            "Token exchange failed (500)",
        ):
            try:
                raise OAuthFlowError(message)
            except OAuthFlowError:
                oauth2.logger.exception("OAuth flow error")

    assert [str(record.exc_info[1]) for record in caplog.records] == [
        "Token exchange failed (500)"
    ]
