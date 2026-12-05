"""The Connectors page and its API: connect once, switch on per agent."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("mcp")

from fastapi.testclient import TestClient  # noqa: E402

from memorizz.mcp import MCPClientManager, catalog, connectors  # noqa: E402
from memorizz.mcp.credentials import EncryptedFileCredentialStore  # noqa: E402
from memorizz.ui import state  # noqa: E402
from memorizz.ui.app import create_app  # noqa: E402

pytestmark = pytest.mark.unit


class _Provider:
    def __init__(self, *agents):
        self.agents = {agent.agent_id: agent for agent in agents}

    def list_memagents(self):
        return list(self.agents.values())

    def retrieve_memagent(self, agent_id):
        return self.agents.get(agent_id)

    def store_memagent(self, agent):
        self.agents[agent.agent_id] = agent
        return agent.agent_id


def _agent(agent_id, name, servers=None):
    return SimpleNamespace(
        agent_id=agent_id, name=name, mcp_servers=list(servers or [])
    )


@pytest.fixture
def ui(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path))
    monkeypatch.delenv("MEMORIZZ_MCP_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("MEMORIZZ_UI_READ_ONLY", raising=False)
    provider = _Provider(_agent("agent-a", "Alpha"), _agent("agent-b", "Beta"))
    client = TestClient(create_app(), follow_redirects=False)
    with monkeypatch.context() as patcher:
        patcher.setitem(state._state, "provider", provider)
        patcher.setitem(state._state, "provider_type", "filesystem")
        patcher.setitem(state._state, "connection_info", {})
        yield client, provider


def _on(provider, agent_id):
    return connectors.enabled_on(provider.agents[agent_id].mcp_servers)


def test_connecting_a_preset_for_two_agents_and_switching_one_off(ui):
    client, provider = ui
    response = client.post(
        "/api/connectors/presets/github",
        json={"token": "ghp_secret", "agent_ids": ["agent-a", "agent-b"]},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["connector"]["name"] == "github"
    assert body["server"]["authenticated"] is True
    assert "ghp_secret" not in str(provider.agents["agent-a"].mcp_servers)
    assert _on(provider, "agent-a") == {"github": "github"}
    assert _on(provider, "agent-b") == {"github": "github"}

    off = client.post("/api/connectors/github/agents/agent-b", json={"enabled": False})
    assert off.json()["enabled"] is False
    assert _on(provider, "agent-b") == {}
    # The sign-in stays for Alpha.
    assert (
        EncryptedFileCredentialStore().get("connector:github")["bearer_token"]
        == "ghp_secret"
    )

    page = client.get("/connectors").text
    assert "<strong>GitHub</strong>" in page and "Alpha" in page
    assert 'data-conn-agent="agent-b"' in page
    assert "ghp_secret" not in page

    bad = client.post("/api/connectors/github/agents/agent-b", json={"enabled": "yes"})
    assert bad.status_code == 400


def test_a_client_only_update_keeps_the_saved_client_id(ui):
    client, _ = ui
    client.post("/api/connectors/presets/x", json={"client_id": "x-app"})
    assert connectors.get("x")["auth"]["client_id"] == "x-app"
    client.post("/api/connectors/presets/x", json={"client_secret": "x-secret"})
    record = connectors.get("x")
    assert record["auth"]["client_id"] == "x-app"
    assert record["auth"]["token_endpoint_auth_method"] == "client_secret_basic"
    assert (
        EncryptedFileCredentialStore().get("connector:x")["oauth_client_secret"]
        == "x-secret"
    )


def test_the_page_moves_agents_own_connections_into_connectors(ui):
    client, provider = ui
    own = MCPClientManager(
        owner_id="agent-a",
        servers=[
            {
                "name": "notion",
                "transport": "streamable_http",
                "url": catalog.NOTION_URL,
                "auth": {"type": "oauth"},
            }
        ],
    ).server_dicts()
    ref = own[0]["auth"]["credential_ref"]
    EncryptedFileCredentialStore().update(ref, {"oauth_tokens": {"access_token": "t"}})
    provider.agents["agent-a"].mcp_servers = own

    page = client.get("/connectors")
    assert page.status_code == 200
    assert _on(provider, "agent-a") == {"notion": "notion"}
    assert (
        EncryptedFileCredentialStore().get("connector:notion")["oauth_tokens"][
            "access_token"
        ]
        == "t"
    )
    # The agent's old copy of the sign-in is gone.
    assert EncryptedFileCredentialStore().get(ref) == {}
    assert "<strong>Notion</strong>" in page.text


def test_custom_connectors_merge_and_removal(ui):
    client, provider = ui
    for name in ("tools", "tools-2"):
        created = client.post(
            "/api/connectors",
            json={
                "config": {
                    "name": name,
                    "transport": "streamable_http",
                    "url": "https://tools.example.com/mcp",
                    "auth": {"type": "bearer", "token": f"{name}-token"},
                },
                "title": "Team tools",
                "agent_id": "agent-a" if name == "tools" else "agent-b",
            },
        )
        assert created.status_code == 200, created.text
    duplicate = client.post(
        "/api/connectors",
        json={
            "config": {
                "name": "tools",
                "transport": "streamable_http",
                "url": "https://x.example/mcp",
            }
        },
    )
    assert duplicate.status_code == 409

    page = client.get("/connectors?connector=tools-2").text
    assert "Merge into Team tools" in page

    merged = client.post("/api/connectors/tools-2/merge", json={"into": "tools"})
    assert merged.json()["agents"] == ["Beta"]
    assert _on(provider, "agent-b") == {"tools": "tools-2"}
    assert connectors.get("tools-2") is None

    removed = client.delete("/api/connectors/tools")
    assert sorted(removed.json()["agents"]) == ["Alpha", "Beta"]
    assert _on(provider, "agent-a") == {} and _on(provider, "agent-b") == {}
    assert EncryptedFileCredentialStore().get("connector:tools") == {}
    assert client.delete("/api/connectors/tools").status_code == 404


def test_signing_in_starts_at_the_account_level(ui, monkeypatch):
    client, _ = ui
    client.post("/api/connectors/presets/notion", json={})
    started = {}

    def begin(self, name, return_to=None):
        started.update(owner=self.owner_id, name=name, return_to=return_to)
        return {"ok": True, "authorization_url": "https://auth.example/start"}

    monkeypatch.setattr(MCPClientManager, "begin_oauth", begin)
    response = client.post("/api/connectors/notion/authorize", json={})
    assert response.json()["authorization_url"] == "https://auth.example/start"
    assert started == {
        "owner": connectors.OWNER_ID,
        "name": "notion",
        "return_to": "/connectors?connector=notion",
    }
    signed_out = client.delete("/api/connectors/notion/sign-in")
    assert signed_out.status_code == 200


def test_connected_apps_has_its_own_page_and_the_sidebar_links_both(ui):
    client, _ = ui
    page = client.get("/connected-apps").text
    assert 'href="/connectors' in page and 'href="/connected-apps"' in page
    assert "Apps using your memory" in page
    assert "Run MemoRizz as an MCP server yourself" in page
