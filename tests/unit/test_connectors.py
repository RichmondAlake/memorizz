"""Connectors: a service connected once for the account, switched on per agent."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("mcp")

from memorizz.mcp import MCPClientManager, catalog, connectors  # noqa: E402
from memorizz.mcp.credentials import EncryptedFileCredentialStore  # noqa: E402
from memorizz.mcp.errors import MCPConfigurationError  # noqa: E402

pytestmark = pytest.mark.unit

NOTION = catalog.NOTION_URL


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path))
    monkeypatch.delenv("MEMORIZZ_MCP_ENCRYPTION_KEY", raising=False)
    return tmp_path


def _sign_in(name: str) -> None:
    """What a finished OAuth sign-in leaves in the connector's record."""
    EncryptedFileCredentialStore().update(
        connectors.credential_ref(name),
        {"oauth_tokens": {"access_token": "token", "token_type": "Bearer"}},
    )


def _status(manager: MCPClientManager, name: str) -> dict:
    return (manager.connection_status(name).get("servers") or [{}])[0]


# ------------------------------------------------------------- the registry


def test_saving_keeps_secrets_out_of_the_registry(home):
    record = connectors.save(
        {
            "name": "github",
            "transport": "streamable_http",
            "url": catalog.GITHUB_URL,
            "auth": {"type": "bearer", "token": "ghp_secret"},
        },
        title="GitHub",
        preset="github",
    )
    assert record["title"] == "GitHub" and record["preset"] == "github"
    assert "ghp_secret" not in connectors.registry_path().read_text()
    assert "credential_ref" not in record["auth"]
    stored = EncryptedFileCredentialStore().get(connectors.credential_ref("github"))
    assert stored["bearer_token"] == "ghp_secret"
    assert [row["name"] for row in connectors.load()] == ["github"]

    # Saving again without a title keeps the one it had.
    again = connectors.save(connectors.server_config(record))
    assert again["title"] == "GitHub" and again["created_at"] == record["created_at"]


def test_invalid_names_are_refused():
    with pytest.raises(MCPConfigurationError):
        connectors.save({"name": "no spaces", "url": NOTION})


# ------------------------------------------------- agents share one sign-in


def test_two_agents_share_one_sign_in_and_keep_their_own_policy():
    first = MCPClientManager(
        owner_id="agent-a", servers=[catalog.preset_config("notion")]
    )
    assert connectors.get("notion")["preset"] == "notion"
    assert _status(first, "notion")["authenticated"] is False

    _sign_in("notion")
    second = MCPClientManager(
        owner_id="agent-b",
        servers=connectors.with_connectors(
            [], [{"connector": "notion", "blocked_tools": ["notion-delete"]}]
        ),
    )
    assert _status(second, "notion")["authenticated"] is True
    assert _status(first, "notion")["authenticated"] is True
    entry = second.server_dicts()[0]
    assert entry["connector"] == "notion" and entry["url"] == NOTION
    assert entry["auth"]["credential_ref"] == "connector:notion"
    assert entry["blocked_tools"] == ["notion-delete"]

    # Taking it off one agent leaves the sign-in for the other.
    assert first.remove_server("notion", delete_credentials=True)
    assert _status(second, "notion")["authenticated"] is True
    # Signing out signs every agent out, but keeps the connector.
    assert second.disconnect("notion")
    assert (
        _status(
            MCPClientManager(owner_id="agent-b", servers=second.server_dicts()),
            "notion",
        )["authenticated"]
        is False
    )
    assert connectors.get("notion") is not None


def test_an_unknown_connector_with_no_location_is_explained():
    with pytest.raises(MCPConfigurationError, match="memorizz connectors add"):
        MCPClientManager(owner_id="a", servers=[{"name": "x", "connector": "nope"}])
    with pytest.raises(MCPConfigurationError, match="Unknown connector"):
        connectors.with_connectors([], ["nope"])


def test_a_new_token_on_one_agent_updates_the_connector_for_all():
    MCPClientManager(
        owner_id="a", servers=[catalog.preset_config("github", token="old")]
    )
    MCPClientManager(
        owner_id="b",
        servers=[
            {
                **catalog.preset_config("github"),
                "auth": {"type": "bearer", "token": "new"},
            }
        ],
    )
    stored = EncryptedFileCredentialStore().get("connector:github")
    assert stored["bearer_token"] == "new"


def test_enable_picks_a_free_server_name_and_disable_removes_it():
    connectors.save(
        {
            "name": "notion",
            "transport": "streamable_http",
            "url": NOTION,
            "auth": {"type": "oauth"},
        }
    )
    own = [
        {
            "name": "notion",
            "transport": "streamable_http",
            "url": "https://other.example/mcp",
        }
    ]
    servers = connectors.enable(own, "notion")
    assert [s["name"] for s in servers] == ["notion", "notion-2"]
    assert connectors.enabled_on(servers) == {"notion": "notion-2"}
    assert connectors.enable(servers, "notion") == servers
    assert connectors.disable(servers, "notion") == own


def test_the_tool_listing_is_shared_with_agents_that_have_not_listed_it(home):
    connectors.save(
        {
            "name": "notion",
            "transport": "streamable_http",
            "url": NOTION,
            "auth": {"type": "oauth"},
        }
    )
    first = MCPClientManager(
        owner_id="a", servers=connectors.with_connectors([], ["notion"])
    )
    tools = [{"name": "notion-search", "inputSchema": {"type": "object"}}]
    first._remember_tool_listing(first.get_server("notion"), tools)
    shared = json.loads(connectors.tool_listing_path().read_text())
    assert "notion" in shared

    second = MCPClientManager(
        owner_id="b", servers=connectors.with_connectors([], ["notion"])
    )
    assert [tool["name"] for tool in second.cached_tools("notion")] == ["notion-search"]

    connectors.delete("notion")
    assert "notion" not in json.loads(connectors.tool_listing_path().read_text())


# ----------------------------------------------------------------- adoption


def _legacy(owner: str, name: str, *, signed_in: bool) -> dict:
    manager = MCPClientManager(
        owner_id=owner,
        servers=[
            {
                "name": name,
                "transport": "streamable_http",
                "url": NOTION,
                "auth": {"type": "oauth", "redirect_uri": catalog.DEFAULT_REDIRECT_URI},
            }
        ],
    )
    server = manager.server_dicts()[0]
    if signed_in:
        EncryptedFileCredentialStore().update(
            server["auth"]["credential_ref"],
            {"oauth_tokens": {"access_token": f"{owner}-token"}},
        )
    return server


def test_adoption_keeps_separate_sign_ins_apart():
    store = EncryptedFileCredentialStore()
    a = _legacy("agent-a", "notion", signed_in=True)
    b = _legacy("agent-b", "notion", signed_in=True)
    c = _legacy("agent-c", "notion", signed_in=False)

    servers_a, stale_a = connectors.adopt(
        "agent-a", [a], agent_name="Alpha", credential_store=store
    )
    servers_b, _ = connectors.adopt(
        "agent-b", [b], agent_name="Beta", credential_store=store
    )
    servers_c, _ = connectors.adopt(
        "agent-c", [c], agent_name="Gamma", credential_store=store
    )

    # The first sign-in becomes the account's Notion.
    assert servers_a[0]["connector"] == "notion" and servers_a[0]["name"] == "notion"
    assert (
        store.get("connector:notion")["oauth_tokens"]["access_token"] == "agent-a-token"
    )
    assert stale_a == [a["auth"]["credential_ref"]]
    # A second account stays its own connector, and the agent keeps its
    # server name, so its tools keep theirs.
    assert servers_b[0]["name"] == "notion"
    assert servers_b[0]["connector"] == "notion-2"
    assert connectors.get("notion-2")["title"] == "Notion (Beta)"
    assert (
        store.get("connector:notion-2")["oauth_tokens"]["access_token"]
        == "agent-b-token"
    )
    # An agent that never signed in uses the account's sign-in.
    assert servers_c[0]["connector"] == "notion"

    # Merging moves the agents over and keeps their server names.
    moved, changed = connectors.repoint(servers_b, "notion-2", "notion")
    assert (
        changed and moved[0]["connector"] == "notion" and moved[0]["name"] == "notion"
    )


# ------------------------------------------------------------------ presets


def test_presets_cover_the_new_services():
    rows = {row["key"]: row for row in catalog.presets()}
    assert {"github", "linear", "sentry", "google-drive", "x", "linkedin"} <= set(rows)
    assert rows["linkedin"]["builtin"] == "linkedin" and rows["linkedin"]["url"] is None
    assert rows["linkedin"]["client_secret"] == "required"
    assert rows["x"]["client_secret"] == "optional"
    assert rows["github"]["auth"] == "bearer"
    assert catalog.preset_key("twitter") == "x"


def test_preset_config_and_preset_for_agree():
    linkedin = catalog.preset_config("linkedin", client_id="li-app", client_secret="s")
    assert linkedin["transport"] == "builtin" and "url" not in linkedin
    assert catalog.preset_for(linkedin)[0] == "linkedin"
    x = catalog.preset_config("x", client_id="x-app", client_secret="s")
    assert x["auth"]["token_endpoint_auth_method"] == "client_secret_basic"
    assert catalog.preset_for({"url": catalog.X_URL + "/"})[0] == "x"
    github = catalog.preset_config("github", token="ghp")
    assert github["auth"] == {"type": "bearer", "token": "ghp"}
    # A server with no URL is not mistaken for LinkedIn.
    assert catalog.preset_for({"name": "local", "command": "npx"}) is None


# ---------------------------------------------------------------- MemAgent


def test_memagent_switches_connectors_on_by_name():
    from memorizz import MemAgent

    connectors.save(
        {
            "name": "notion",
            "transport": "streamable_http",
            "url": NOTION,
            "auth": {"type": "oauth"},
        },
        preset="notion",
    )
    agent = MemAgent(memory_provider=False, auto_register=False, connectors=["notion"])
    try:
        assert agent.mcp_servers[0]["connector"] == "notion"
        assert agent.mcp_servers[0]["url"] == NOTION
        connectors.save(
            {
                "name": "linear",
                "transport": "streamable_http",
                "url": catalog.LINEAR_URL,
                "auth": {"type": "oauth"},
            }
        )
        agent.with_connectors("linear")
        assert sorted(connectors.enabled_on(agent.mcp_servers)) == ["linear", "notion"]
    finally:
        agent.close()
    with pytest.raises(MCPConfigurationError, match="Unknown connector 'slack'"):
        MemAgent(memory_provider=False, auto_register=False, connectors=["slack"])
