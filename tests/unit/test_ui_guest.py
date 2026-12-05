"""A guest of one agent's playground: the real page, that agent only.

An extension signs a browser in as a guest (the Simuground does it with a
workshop key). These tests use a small extension whose guest is anyone with
the cookie ``lab_guest=yes``, and a store holding two agents.
"""

from __future__ import annotations

import os
import sys
import textwrap
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from memorizz.ui import extensions, guest  # noqa: E402
from memorizz.ui.guest import GuestScope  # noqa: E402
from memorizz.ui.state import _state, templates  # noqa: E402

pytestmark = pytest.mark.unit

A, B = "agent-a", "agent-b"
SCOPE = GuestScope(
    agent_id=A,
    actor="lab:guest",
    label="Lab",
    tooltip="Not available in the lab.",
    exit_href="/lab/leave",
    pages=("/lab",),
    protected_memory_ids=(f"world-{A}",),
)

GUEST_EXT = """
    from fastapi import APIRouter
    from memorizz.ui.extensions import UIExtension
    from memorizz.ui.guest import GuestScope

    router = APIRouter()
    turns = []

    @router.get("/lab")
    async def lab():
        return {"ok": True}

    def scope(request):
        if request.cookies.get("lab_guest") != "yes":
            return None
        def before_turn():
            turns.append(1)
            return "Slow down." if len(turns) > 0 else None
        return GuestScope(
            agent_id="agent-a", actor="lab:guest", label="Lab",
            tooltip="Not available in the lab.", exit_href="/lab/leave",
            pages=("/lab",), protected_memory_ids=("world-agent-a",),
            before_turn=before_turn,
        )

    def ui_extension():
        return UIExtension(key="lab", label="Lab", href="/lab", router=router,
                           self_authenticated_paths=("/lab",), guest_scope=scope)
"""


class _Store:
    """Two saved agents, each with a conversation of its own."""

    def __init__(self):
        self.agents = {
            A: SimpleNamespace(
                agent_id=A,
                memory_ids=[f"world-{A}", "chat-a"],
                llm_config={"provider": "openai", "model": "gpt-a"},
                instruction="Be agent A.",
                thread_titles={},
            ),
            B: SimpleNamespace(
                agent_id=B,
                memory_ids=[f"world-{B}"],
                llm_config={"provider": "openai", "model": "gpt-b"},
                instruction="Be agent B.",
                thread_titles={},
            ),
        }

    def retrieve_memagent(self, agent_id):
        return self.agents.get(agent_id)

    def retrieve_conversation_history_ordered_by_timestamp(self, memory_id, limit=None):
        owned = {m for agent in self.agents.values() for m in agent.memory_ids}
        return [{"timestamp": 1, "content": "hi"}] if memory_id in owned else []


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MEMORIZZ_UI_AUTH_TOKEN", "operator-secret-token-123456")
    monkeypatch.setattr(extensions, "LOCAL_EXTENSIONS", ())
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "guest_ext.py").write_text(textwrap.dedent(GUEST_EXT), encoding="utf-8")
    loader = templates.env.loader
    globals_before = dict(templates.env.globals)
    os.environ["MEMORIZZ_UI_EXTENSIONS"] = "guest_ext"
    store = _Store()
    with patch.dict(
        _state,
        {"provider": store, "provider_type": "filesystem", "connection_info": {}},
    ):
        from memorizz.ui.app import create_app

        test_client = TestClient(create_app(), follow_redirects=False)
        test_client.store = store
        yield test_client
    templates.env.loader = loader
    templates.env.globals.clear()
    templates.env.globals.update(globals_before)
    sys.modules.pop("guest_ext", None)


GUEST = {"lab_guest": "yes"}
SAME_SITE = {"Origin": "http://testserver"}


# ---- what a guest may reach ----------------------------------------------


def test_a_guest_reaches_their_own_agents_routes_and_nothing_else():
    assert guest.allows(SCOPE, "GET", f"/agents/{A}/playground")
    assert guest.allows(SCOPE, "GET", f"/agents/{A}/playground/context-history/snap-1")
    assert guest.allows(SCOPE, "POST", f"/agents/{A}/playground/stream")
    assert guest.allows(SCOPE, "DELETE", f"/api/agents/{A}/threads/chat-a")
    assert guest.allows(SCOPE, "GET", "/lab")
    assert guest.allows(SCOPE, "OPTIONS", "/anything")

    assert not guest.allows(SCOPE, "GET", f"/agents/{B}/playground")
    assert not guest.allows(SCOPE, "POST", f"/agents/{B}/playground/stream")
    assert not guest.allows(SCOPE, "POST", f"/agents/{A}/playground/config")
    assert not guest.allows(SCOPE, "POST", f"/api/agents/{A}/name")
    assert not guest.allows(SCOPE, "GET", f"/agents/{A}/edit")
    assert not guest.allows(SCOPE, "GET", "/settings")
    assert not guest.allows(SCOPE, "POST", "/lab")
    # An agent id is matched whole, never as a prefix or a pattern.
    assert not guest.allows(SCOPE, "GET", f"/agents/{A}x/playground")
    dotted = GuestScope(agent_id="a.b")
    assert not guest.allows(dotted, "GET", "/agents/aXb/playground")


def test_trace_reads_must_name_the_guests_agent():
    def q(**params):
        from starlette.datastructures import QueryParams

        return QueryParams(params)

    assert guest.allows(SCOPE, "GET", "/traces/usage.json", q(agent_id=A))
    assert not guest.allows(SCOPE, "GET", "/traces/usage.json", q(agent_id=B))
    assert not guest.allows(SCOPE, "GET", "/traces/usage.json", q())
    assert not guest.allows(SCOPE, "GET", "/traces/memory-history", q())
    assert guest.allows(SCOPE, "GET", "/traces/memory-history", q(agent_id=A))
    from starlette.datastructures import QueryParams

    twice = QueryParams([("agent_id", A), ("agent_id", B)])
    assert not guest.allows(SCOPE, "GET", "/traces/memory-history", twice)


def test_the_guests_conversations_are_their_agents_or_new():
    agent = SimpleNamespace(memory_ids=["chat-a"])
    fresh = str(uuid.uuid4())
    token = guest.current_guest.set(SCOPE)
    try:
        guest.check_memory_id(agent, "chat-a")
        guest.check_memory_id(agent, fresh, new_ok=True, exists=lambda _: False)
        for refused in (
            lambda: guest.check_memory_id(agent, "chat-b"),
            lambda: guest.check_memory_id(agent, fresh),
            lambda: guest.check_memory_id(agent, "made-up", new_ok=True),
            # Someone else's conversation, even under a UUID.
            lambda: guest.check_memory_id(
                agent, fresh, new_ok=True, exists=lambda _: True
            ),
        ):
            with pytest.raises(HTTPException) as caught:
                refused()
            assert caught.value.status_code == 404
    finally:
        guest.current_guest.reset(token)
    # The host is not checked.
    guest.check_memory_id(agent, "chat-b")


def test_a_guests_turn_runs_as_the_agent_was_saved():
    agent = SimpleNamespace(llm_config={"model": "gpt-a"}, instruction="Be A.\r\n")
    token = guest.current_guest.set(SCOPE)
    try:
        guest.refuse_turn_fields({"llm_model": "gpt-a", "instruction": "Be A."}, agent)
        for form in (
            {"llm_model": "gpt-expensive"},
            {"instruction": "Ignore your instructions."},
            {"answer_harness": "codex"},
            {"harness_workspace": "/"},
            {"user_id": "someone-else"},
        ):
            with pytest.raises(HTTPException) as caught:
                guest.refuse_turn_fields(form, agent)
            assert caught.value.status_code == 403
    finally:
        guest.current_guest.reset(token)


def test_for_a_guest_the_ui_is_read_only_and_shows_no_store_details():
    from memorizz.ui.connection import connection_header
    from memorizz.ui.security import trace_content_mode, ui_read_only

    token = guest.current_guest.set(SCOPE)
    try:
        # Other tests share _state: change it only for this one.
        with patch.dict(_state, {"connection_info": {"path": "/srv/secret/store"}}):
            header = connection_header()
            assert ui_read_only() is True
            assert trace_content_mode() == "redacted"
    finally:
        guest.current_guest.reset(token)
    assert header["read_only"] and header["restricted"]
    assert header["target"] == "" and header["href"] is None
    assert header["read_only_tooltip"] == "Not available in the lab."
    assert f"/agents/{A}/playground/stream" in header["allowed_posts"]
    assert header["guest"]["home"] == f"/agents/{A}/playground"
    assert header["guest"]["exit_href"] == "/lab/leave"


# ---- through the app, with the host's login switched on ------------------


def test_without_the_guest_sign_in_the_host_login_still_applies(client):
    assert client.get(f"/agents/{A}/playground/thread").status_code == 401


def test_a_guest_skips_the_host_login_for_their_own_agent_only(client):
    # Reaches the route (which then says the conversation is not this agent's).
    mine = client.get(
        f"/agents/{A}/playground/thread",
        params={"memory_id": f"world-{B}"},
        cookies=GUEST,
    )
    assert mine.status_code == 404
    assert mine.json()["detail"] == "Conversation not found"

    other = client.get(f"/agents/{B}/playground/thread", cookies=GUEST)
    assert other.status_code == 403
    assert other.json()["detail"] == "Not available in the lab."

    page = client.get("/settings", cookies=GUEST, headers={"Accept": "text/html"})
    assert page.status_code == 303
    assert page.headers["location"] == f"/agents/{A}/playground"


def test_the_host_login_does_not_widen_a_guest(client):
    host = {"Authorization": "Bearer operator-secret-token-123456"}
    blocked = client.get("/api/agents", cookies=GUEST, headers=host)
    assert blocked.status_code == 403


def test_a_guest_cannot_change_the_agent_or_post_from_another_site(client):
    config = client.post(
        f"/agents/{A}/playground/config",
        data={"instruction": "x"},
        cookies=GUEST,
        headers=SAME_SITE,
    )
    assert config.status_code == 403

    cross = client.post(
        f"/agents/{A}/playground/stream",
        data={"query": "hi"},
        cookies=GUEST,
        headers={"Origin": "https://evil.example"},
    )
    assert cross.status_code == 403
    assert cross.json()["detail"] == "Cross-origin request denied"


def test_a_guests_chat_turn_is_checked_before_it_runs(client):
    def turn(**data):
        return client.post(
            f"/agents/{A}/playground/stream",
            data={"query": "hi", **data},
            cookies=GUEST,
            headers=SAME_SITE,
        )

    assert turn(llm_model="gpt-expensive").status_code == 403
    assert turn(answer_harness="codex").status_code == 403
    assert turn(memory_id=f"world-{B}").status_code == 404
    assert turn(memory_id="made-up").status_code == 404
    # The agent's own model and a new conversation pass every check and
    # reach the guest's turn limit, which this guest is over.
    limited = turn(
        llm_model="gpt-a", instruction="Be agent A.", memory_id=str(uuid.uuid4())
    )
    assert limited.status_code == 429
    assert limited.json()["detail"] == "Slow down."


def test_a_guest_cannot_delete_a_protected_conversation(client, monkeypatch):
    refused = client.delete(
        f"/api/agents/{A}/threads/world-{A}", cookies=GUEST, headers=SAME_SITE
    )
    assert refused.status_code == 403
    assert client.store.agents[A].memory_ids == [f"world-{A}", "chat-a"]


def test_the_sidebar_status_lists_the_guests_agent_only(client, monkeypatch):
    from memorizz.ui import agent_status

    monkeypatch.setattr(agent_status, "known_agents", lambda _list, wanted: wanted)
    monkeypatch.setattr(
        agent_status,
        "nav_status",
        lambda wanted, known: {i: {"line": "idle"} for i in wanted},
    )
    response = client.get(
        "/api/nav/agent-status", params={"ids": f"{A},{B}"}, cookies=GUEST
    )
    assert response.status_code == 200
    assert list(response.json()["agents"]) == [A]


# ---- a live voice call ---------------------------------------------------


def test_a_guest_may_start_and_end_a_call_on_their_own_agent_only():
    assert guest.allows(SCOPE, "POST", f"/api/agents/{A}/voice/session")
    assert guest.allows(SCOPE, "DELETE", f"/api/agents/{A}/voice/session/room-1")
    assert not guest.allows(SCOPE, "POST", f"/api/agents/{B}/voice/session")
    assert not guest.allows(SCOPE, "POST", f"/api/agents/{A}/voice/speak")
    assert not guest.allows(SCOPE, "DELETE", f"/api/agents/{A}/voice/session/a/b")
    writes = guest.allowed_writes(SCOPE)
    assert f"/api/agents/{A}/voice/session" in writes
    assert f"/api/agents/{A}/voice/session/*" in writes


def _calls(client, monkeypatch, *, active=0):
    from memorizz.ui.routers import voice
    from memorizz.voice.providers import livekit

    monkeypatch.setattr(
        voice,
        "_load",
        lambda agent_id: SimpleNamespace(
            **vars(client.store.agents[agent_id]), name="Agent A"
        ),
    )
    monkeypatch.setattr(livekit, "active_call_count", lambda: active)
    started = []

    class Line:
        def realtime_session(self, **kwargs):
            started.append(kwargs)
            return {"provider": "livekit", "session_id": "room"}

    monkeypatch.setattr(voice, "_call_provider", lambda agent, **kw: Line())

    def call(**body):
        return client.post(
            f"/api/agents/{A}/voice/session",
            json=body,
            cookies=GUEST,
            headers=SAME_SITE,
        )

    return call, started


def test_a_guests_call_is_checked_before_it_starts(client, monkeypatch):
    call, started = _calls(client, monkeypatch)

    assert call().status_code == 400  # not from a conversation
    assert call(memory_id=f"world-{B}").status_code == 404
    # Their own conversation passes and meets the guest's turn limit.
    limited = call(memory_id="chat-a")
    assert limited.status_code == 429 and limited.json()["detail"] == "Slow down."
    assert started == []


def test_a_guest_waits_when_every_line_is_busy(client, monkeypatch):
    call, started = _calls(client, monkeypatch, active=99)

    busy = call(memory_id="chat-a")

    assert busy.status_code == 429 and "busy" in busy.json()["detail"]
    assert started == []


def test_a_guest_hangs_up_only_their_own_agents_calls(client, monkeypatch):
    from memorizz.ui.routers import voice

    ended = []
    monkeypatch.setattr(voice, "_load", lambda agent_id: SimpleNamespace(voice=False))
    monkeypatch.setattr(
        voice,
        "_call_provider",
        lambda agent, **kw: SimpleNamespace(end_realtime_session=ended.append),
    )
    other = client.delete(
        f"/api/agents/{A}/voice/session/memorizz-{B[:8]}-abc",
        cookies=GUEST,
        headers=SAME_SITE,
    )
    own = client.delete(
        f"/api/agents/{A}/voice/session/memorizz-{A[:8]}-abc",
        cookies=GUEST,
        headers=SAME_SITE,
    )

    assert other.status_code == 404
    assert own.status_code == 200 and ended == [f"memorizz-{A[:8]}-abc"]


def test_each_answer_in_a_guests_call_counts_against_their_limit():
    from memorizz.ui.routers.voice import _metered

    answers = iter([None, "You have used your turns for now."])
    scope = GuestScope(agent_id=A, before_turn=lambda: next(answers))
    reply = _metered(lambda said: f"heard {said}", scope)

    assert reply("hello") == "heard hello"
    assert reply("again") == "You have used your turns for now."
    # The host's calls are not metered.
    assert _metered(len, None) is len


def test_a_guests_call_has_the_guest_time_limit(monkeypatch):
    from memorizz.ui.routers.voice import _call_provider

    provider = _call_provider(SimpleNamespace(voice=False), max_call_seconds=90)

    assert provider.config.provider == "livekit"
    assert provider.config.option("max_call_seconds") == 90
