"""Built-in connectors: plain OAuth 2.0 sign-in and the LinkedIn server.

LinkedIn's API is faked here; nothing leaves the machine.
"""

from __future__ import annotations

import time
from urllib.parse import parse_qs, urlparse

import pytest

pytest.importorskip("mcp")

from memorizz.mcp import MCPClientManager, catalog, connectors  # noqa: E402
from memorizz.mcp.builtin import begin_sign_in, linkedin, oauth2  # noqa: E402
from memorizz.mcp.credentials import EncryptedFileCredentialStore  # noqa: E402
from memorizz.mcp.errors import MCPAuthorizationRequired  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path))
    monkeypatch.delenv("MEMORIZZ_MCP_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv(linkedin.API_VERSION_ENV, raising=False)
    return tmp_path


class _Response:
    def __init__(self, status=200, payload=None, headers=None):
        self.status_code = status
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}
        self.text = str(payload)

    def json(self):
        return self._payload


def _connect_linkedin(*, signed_in=True, expires_in=None, refresh=None):
    config = catalog.preset_config(
        "linkedin", client_id="li-app", client_secret="li-secret"
    )
    record = connectors.save(config, title="LinkedIn", preset="linkedin")
    if signed_in:
        tokens = {"access_token": "li-token", "token_type": "Bearer"}
        if expires_in is not None:
            tokens["expires_at"] = int(time.time() + expires_in)
        if refresh:
            tokens["refresh_token"] = refresh
        EncryptedFileCredentialStore().update(
            "connector:linkedin", {"oauth_tokens": tokens}
        )
    return record


# ------------------------------------------------------------------ OAuth 2


def test_the_authorization_request_carries_state_and_pkce_when_asked():
    plain = oauth2.authorization_request(
        linkedin.ENDPOINTS, client_id="li-app", redirect_uri="http://127.0.0.1:8765/cb"
    )
    query = parse_qs(urlparse(plain.url).query)
    assert query["client_id"] == ["li-app"] and query["state"] == [plain.state]
    assert query["scope"] == ["openid profile email w_member_social"]
    assert plain.verifier is None and "code_challenge" not in query

    pkce = oauth2.OAuthEndpoints(
        authorize_url="https://auth.example/authorize",
        token_url="https://auth.example/token",
        scopes=("read",),
        pkce=True,
    )
    request = oauth2.authorization_request(pkce, client_id="c", redirect_uri="r")
    query = parse_qs(urlparse(request.url).query)
    assert request.verifier and query["code_challenge_method"] == ["S256"]


def test_signing_in_stores_tokens_in_the_connector(monkeypatch):
    _connect_linkedin(signed_in=False)
    manager = connectors.manager()
    server = manager.get_server("linkedin")
    request, finish = begin_sign_in(server)
    assert request.url.startswith(linkedin.ENDPOINTS.authorize_url)

    posted = {}

    def post(url, data=None, auth=None, **kwargs):
        posted.update(url=url, data=data, auth=auth)
        return _Response(payload={"access_token": "fresh", "expires_in": 5184000})

    monkeypatch.setattr(oauth2.requests, "post", post)
    assert finish(EncryptedFileCredentialStore(), "the-code")["ok"] is True
    # LinkedIn takes the client secret in the form body.
    assert posted["data"]["client_secret"] == "li-secret" and posted["auth"] is None
    assert posted["data"]["code"] == "the-code"
    tokens = EncryptedFileCredentialStore().get("connector:linkedin")["oauth_tokens"]
    assert tokens["access_token"] == "fresh" and tokens["expires_at"] > time.time()
    status = manager.connection_status("linkedin")["servers"][0]
    assert status["authenticated"] is True and status["builtin"] == "linkedin"


def test_an_expired_sign_in_with_no_refresh_asks_to_sign_in_again():
    _connect_linkedin(expires_in=10)
    store = EncryptedFileCredentialStore()
    with pytest.raises(MCPAuthorizationRequired, match="expired"):
        oauth2.access_token(
            linkedin.ENDPOINTS,
            store,
            "connector:linkedin",
            client_id="li-app",
            service="LinkedIn",
        )
    assert store.get("connector:linkedin")["sign_in_lapsed_at"]
    status = connectors.manager().connection_status("linkedin")["servers"][0]
    assert status["authenticated"] is False


def test_a_token_about_to_expire_is_refreshed_and_keeps_its_refresh_token(monkeypatch):
    _connect_linkedin(expires_in=10, refresh="keep-me")
    calls = []

    def post(url, data=None, auth=None, **kwargs):
        calls.append(data)
        return _Response(payload={"access_token": "renewed", "expires_in": 3600})

    monkeypatch.setattr(oauth2.requests, "post", post)
    store = EncryptedFileCredentialStore()
    token = oauth2.access_token(
        linkedin.ENDPOINTS,
        store,
        "connector:linkedin",
        client_id="li-app",
        service="LinkedIn",
    )
    assert token == "renewed" and calls[0]["grant_type"] == "refresh_token"
    assert store.get("connector:linkedin")["oauth_tokens"]["refresh_token"] == "keep-me"


def test_basic_client_auth_sends_the_secret_as_a_header(monkeypatch):
    seen = {}

    def post(url, data=None, auth=None, **kwargs):
        seen.update(data=data, auth=auth)
        return _Response(payload={"access_token": "t"})

    monkeypatch.setattr(oauth2.requests, "post", post)
    endpoints = oauth2.OAuthEndpoints(
        authorize_url="a", token_url="t", scopes=(), client_auth="client_secret_basic"
    )
    oauth2._token_request(
        endpoints, {"grant_type": "x"}, client_id="id", client_secret="s"
    )
    assert seen["auth"] == ("id", "s") and "client_secret" not in seen["data"]


def test_a_refused_code_is_reported():
    with pytest.raises(MCPAuthorizationRequired, match="invalid_grant"):

        class Refuse:
            status_code = 400

            def json(self):
                return {"error": "invalid_grant"}

        import unittest.mock as mock

        with mock.patch.object(oauth2.requests, "post", return_value=Refuse()):
            oauth2._token_request(
                linkedin.ENDPOINTS, {}, client_id="c", client_secret=None
            )


# ----------------------------------------------------------------- LinkedIn


def test_post_text_is_escaped_but_links_still_work():
    text = "Ship it (v2) #launch @team https://example.com/a_b?x=(1)"
    escaped = linkedin.escape_commentary(text)
    assert escaped.startswith("Ship it \\(v2\\) \\#launch \\@team ")
    assert "https://example.com/a_b?x=" in escaped


def test_the_linkedin_tools_and_their_approval_rules():
    _connect_linkedin()
    manager = connectors.manager()
    listed = manager.list_tools("linkedin")
    assert listed["ok"], listed
    names = {tool["name"] for tool in listed["tools"]}
    assert names == {"get_profile", "create_post", "delete_post"}
    assert manager.tool_requires_approval("linkedin", "get_profile") is False
    assert manager.tool_requires_approval("linkedin", "create_post") is True
    assert manager.tool_requires_approval("linkedin", "delete_post") is True


def test_reading_the_profile_through_an_agent(monkeypatch):
    _connect_linkedin()
    requests_made = []

    def request(method, url, json=None, headers=None, **kwargs):
        requests_made.append((method, url, headers))
        return _Response(
            payload={
                "sub": "abc123",
                "name": "Ada Lovelace",
                "email": "ada@example.com",
            }
        )

    monkeypatch.setattr(linkedin.requests, "request", request)
    agent = MCPClientManager(
        owner_id="agent-a", servers=connectors.with_connectors([], ["linkedin"])
    )
    result = agent.call_tool("linkedin", "get_profile", {})
    assert result["ok"], result
    assert "urn:li:person:abc123" in str(result)
    method, url, headers = requests_made[0]
    assert (
        url.endswith("/v2/userinfo") and headers["Authorization"] == "Bearer li-token"
    )
    state = EncryptedFileCredentialStore().get("connector:linkedin")["builtin_state"]
    assert state == {"linkedin_member": "abc123"}


def test_a_post_goes_to_the_posts_api_as_the_member(monkeypatch):
    _connect_linkedin()
    EncryptedFileCredentialStore().update(
        "connector:linkedin", {"builtin_state": {"linkedin_member": "abc123"}}
    )
    monkeypatch.setenv(linkedin.API_VERSION_ENV, "202701")
    sent = {}

    def request(method, url, json=None, headers=None, **kwargs):
        sent.update(method=method, url=url, json=json, headers=headers)
        return _Response(status=201, headers={"x-restli-id": "urn:li:share:42"})

    monkeypatch.setattr(linkedin.requests, "request", request)
    server = connectors.manager().get_server("linkedin")
    from memorizz.mcp.builtin import SPECS, BuiltinContext

    client = linkedin.LinkedInClient(
        BuiltinContext(
            server=server, store=EncryptedFileCredentialStore(), spec=SPECS["linkedin"]
        )
    )
    result = client.create_post("Hello (world)", "CONNECTIONS")
    assert result["post_urn"] == "urn:li:share:42"
    assert result["url"] == "https://www.linkedin.com/feed/update/urn:li:share:42/"
    assert sent["url"] == "https://api.linkedin.com/rest/posts"
    assert sent["headers"]["LinkedIn-Version"] == "202701"
    assert sent["headers"]["X-Restli-Protocol-Version"] == "2.0.0"
    assert sent["json"]["author"] == "urn:li:person:abc123"
    assert sent["json"]["commentary"] == "Hello \\(world\\)"
    assert sent["json"]["visibility"] == "CONNECTIONS"


def test_a_revoked_sign_in_is_marked_and_explained(monkeypatch):
    _connect_linkedin()
    monkeypatch.setattr(
        linkedin.requests,
        "request",
        lambda *a, **k: _Response(status=401, payload={"message": "expired"}),
    )
    agent = MCPClientManager(
        owner_id="agent-a", servers=connectors.with_connectors([], ["linkedin"])
    )
    result = agent.call_tool("linkedin", "get_profile", {})
    assert result["ok"] is False
    assert "LinkedIn refused the saved sign-in" in str(result["result"])
    status = connectors.manager().connection_status("linkedin")["servers"][0]
    assert status["authenticated"] is False


def test_linkedin_needs_its_app_before_it_can_sign_in():
    connectors.save(
        catalog.preset_config("linkedin"), title="LinkedIn", preset="linkedin"
    )
    status = connectors.manager().connection_status("linkedin")["servers"][0]
    assert status["authenticated"] is False
    started = connectors.manager()
    with pytest.raises(MCPAuthorizationRequired, match="client ID"):
        begin_sign_in(started.get_server("linkedin"))
