"""A turn works in one memory and may read others: ``also_recall_from``.

A turn reads and writes the one memory named by ``memory_id``. The memories
named by ``also_recall_from`` (a team's shared memory, say) are read beside
it: their conversations and their entity records, each marked with where it
came from. Nothing is ever written to them.
"""

from __future__ import annotations

import json
from typing import Any, List
from unittest.mock import patch

import pytest

from memorizz import MemAgentBuilder
from memorizz.enums import MemoryType
from memorizz.memagent import MemAgent
from memorizz.memagent.models import MemAgentModel
from memorizz.memory_provider import FileSystemConfig, FileSystemProvider
from memorizz.retrieval import RetrievalPolicy

pytestmark = pytest.mark.unit

TEAM, DESK = "fern-ember", "support-desk"
ASK = "Is the Spring Sale still on, and when does it end?"


class _Model:
    """Answers with a fixed line and keeps what it was sent."""

    model = "stub"

    def __init__(self):
        self.sent: List[str] = []

    def generate(self, messages, tools=None, **kwargs):
        self.sent.append("\n".join(str(m.get("content") or "") for m in messages))
        return "Noted."

    def generate_stream(self, messages, tools=None, **kwargs):
        text = self.generate(messages, tools=tools)
        yield {"type": "content", "content": text}
        yield {"type": "done", "content": text}

    def get_config(self):
        return {"provider": "openai", "model": "stub"}

    def get_context_window_tokens(self):
        return 32768

    def get_last_usage(self):
        return None


@pytest.fixture()
def provider(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path / "home"))
    store = FileSystemProvider(
        FileSystemConfig(root_path=tmp_path / "memory", embedding_provider=None)
    )
    yield store
    store.close()


def _agent(provider, model=None, name="Sam", writes=False, **options: Any) -> MemAgent:
    agent = MemAgent(
        name=name,
        model=model or _Model(),
        memory_provider=provider,
        auto_register=False,
        streaming=False,
        **options,
    )
    # No background capture: these tests place every record themselves.
    return agent.with_entity_memory(True, capture=False, policy={"writes": writes})


def _record(agent: MemAgent, memory_id: str, name: str, **attributes: str) -> str:
    saved = agent.entity_memory_manager.upsert_entity_from_tool(
        entity_id=None,
        name=name,
        entity_type="decision",
        attributes=[{"name": k, "value": v} for k, v in attributes.items()],
        relations=None,
        metadata=None,
        memory_id=memory_id,
    )
    return saved if isinstance(saved, str) else str(saved.get("entity_id"))


def _rows(provider, kind: MemoryType, memory_id: str) -> List[dict]:
    return [r for r in provider.list_all(kind) or [] if r.get("memory_id") == memory_id]


def _settle(*agents: MemAgent) -> None:
    """Let each agent's background writes land: after a turn it backfills
    the embeddings of the rows it wrote and records what it recalled."""
    from concurrent.futures import wait

    for agent in agents:
        with agent._embedding_backfill_lock:
            pending = list(agent._embedding_backfill_futures)
        wait(pending, timeout=30)
        agent.wait_for_memory_upkeep(30)


def _snapshot(provider, memory_id: str, *settled: MemAgent) -> str:
    """Everything a memory holds, to prove a turn left it alone. The agents
    named have finished their background writes first, so a late write by
    the reader is caught and a late write by the owner is not mistaken for
    one."""
    _settle(*settled)
    kinds = (MemoryType.ENTITY_MEMORY, MemoryType.CONVERSATION_MEMORY)
    rows = [
        {k: v for k, v in row.items() if k not in ("embedding", "last_accessed")}
        for kind in kinds
        for row in _rows(provider, kind, memory_id)
    ]
    return json.dumps(rows, sort_keys=True, default=str)


@pytest.fixture()
def team(provider):
    """A team memory with a decision on record, and Mara having said it."""
    mara = _agent(provider, name="Mara", writes=True)
    _record(mara, TEAM, "Spring Sale 2027", end_date="12 March 2027")
    mara.run("The Spring Sale now ends on 12 March 2027.", memory_id=TEAM)
    _settle(mara)
    return mara


# --- one memory per turn ---------------------------------------------------


@pytest.mark.parametrize("several", [[DESK, TEAM], (DESK, TEAM), {DESK}])
def test_memory_id_is_one_memory_and_a_list_is_refused(provider, several):
    """A list used to become one memory named "['support-desk', ...]"."""
    agent = _agent(provider)
    for call in (
        lambda: agent.run(ASK, memory_id=several),
        lambda: list(agent.run_stream(ASK, memory_id=several)),
        lambda: agent.run_stream_events(ASK, memory_id=several),
    ):
        with pytest.raises(TypeError, match="also_recall_from"):
            call()
    assert agent.memory_ids == [] and agent._current_memory_id is None
    assert not provider.list_all(MemoryType.CONVERSATION_MEMORY)


# --- reading other memories ------------------------------------------------


def test_a_turn_reads_the_team_record_from_a_memory_of_its_own(provider, team):
    model = _Model()
    sam = _agent(provider, model)

    sam.run(ASK, memory_id=DESK)
    assert "12 March 2027" not in model.sent[-1]  # alone, he cannot see it

    before = _snapshot(provider, TEAM)
    sam.run(ASK, memory_id=DESK, thread_id="case-2", also_recall_from=[TEAM])
    told = model.sent[-1]
    assert "Entity memory facts from other memories this conversation may read" in told
    assert f"From memory {TEAM}:" in told
    assert "end_date: 12 March 2027" in told
    assert "cannot change them" in told
    # What was said there is recalled too, and says where it came from.
    assert f"from memory {TEAM}]" in told
    # The turn was written to the desk only; the team's memory is untouched,
    # also once the reader's background work is done.
    assert _snapshot(provider, TEAM, sam) == before
    assert len(_rows(provider, MemoryType.CONVERSATION_MEMORY, DESK)) == 4
    assert not _rows(provider, MemoryType.ENTITY_MEMORY, DESK)
    # One call's reach is not the agent's.
    assert sam.retrieval_policy.also_recall_from == ()


def test_a_streamed_turn_reads_them_too(provider, team):
    model = _Model()
    sam = _agent(provider, model)
    with pytest.warns(DeprecationWarning):
        list(sam.run_stream(ASK, memory_id=DESK, also_recall_from=[TEAM]))
    assert f"From memory {TEAM}:" in model.sent[-1]


def test_an_agent_can_be_set_to_read_a_memory_every_turn(provider, team):
    model = _Model()
    sam = _agent(provider, model).with_also_recall_from([TEAM])
    assert sam.describe_memory()["also_recall_from"] == [TEAM]
    assert sam.describe_memory()["also_recall_active"] is True

    sam.run(ASK, memory_id=DESK)
    assert f"From memory {TEAM}:" in model.sent[-1]
    # One call can read nothing else, or something else.
    sam.run(ASK, memory_id=DESK, thread_id="t2", also_recall_from=[])
    assert f"From memory {TEAM}:" not in model.sent[-1]

    sam.save()
    again = MemAgent.load(sam.agent_id, memory_provider=provider, model=_Model())
    assert again.retrieval_policy.also_recall_from == (TEAM,)
    sam.with_also_recall_from(None)
    assert sam.retrieval_policy.also_recall_from == ()


def test_the_builder_names_the_memories_on_top_of_a_policy(provider):
    agent = (
        MemAgentBuilder()
        .with_name("Sam")
        .with_memory_provider(provider)
        .with_retrieval_policy(RetrievalPolicy(max_items=2))
        .with_also_recall_from(TEAM)
        .build()
    )
    assert agent.retrieval_policy.also_recall_from == (TEAM,)
    assert agent.retrieval_policy.max_items == 2


@pytest.mark.parametrize(
    "policy",
    [
        RetrievalPolicy(conversation_scope="thread", also_recall_from=[TEAM]),
        RetrievalPolicy.sealed(also_recall_from=[TEAM]),
        RetrievalPolicy(entity_scope="disabled", also_recall_from=[TEAM]),
    ],
)
def test_a_scoped_or_sealed_policy_reads_no_other_records(provider, team, policy):
    model = _Model()
    sam = _agent(provider, model)
    sam.run(ASK, memory_id=DESK, retrieval_policy=policy)
    assert f"From memory {TEAM}:" not in model.sent[-1]


def test_only_the_same_users_records_are_read(provider):
    mara = _agent(provider, name="Mara", writes=True)
    mara.entity_memory_manager.upsert_entity_from_tool(
        entity_id=None,
        name="Spring Sale 2027",
        entity_type="decision",
        attributes=[{"name": "end_date", "value": "12 March 2027"}],
        relations=None,
        metadata=None,
        memory_id=TEAM,
        user_id="someone-else",
    )
    model = _Model()
    _agent(provider, model).run(
        ASK, memory_id=DESK, user_id="priya", also_recall_from=[TEAM]
    )
    assert "12 March 2027" not in model.sent[-1]


def test_a_colleagues_chat_is_not_listed_as_the_agents_own(provider, team):
    """The digest of "your other conversations" is this agent's own; what a
    colleague said in a shared memory is recalled, not attributed."""
    model = _Model()
    sam = _agent(provider, model)
    sam.run("Remind me what we agreed.", memory_id=DESK, also_recall_from=[TEAM])
    assert "Your other recent conversations with this person" not in model.sent[-1]

    sam.run("Which plants are on offer?", memory_id=TEAM)  # now he has one there
    sam.run("And now?", memory_id=DESK, thread_id="t2", also_recall_from=[TEAM])
    told = model.sent[-1]
    assert 'Opened with: "Which plants are on offer?"' in told
    assert 'Opened with: "The Spring Sale now ends' not in told


# --- the entity tools ------------------------------------------------------


def _tool(agent: MemAgent, name: str):
    return agent.tool_manager.get_tool_callable(name)


def _in_turn(agent: MemAgent, memory_id: str, others: List[str]):
    """Put the agent where a turn in ``memory_id`` reading ``others`` is."""
    agent._current_memory_id = memory_id
    agent._retrieval_policy_override = agent._policy_also_recalling(None, others)


def test_the_lookup_tool_returns_other_memories_records_apart_and_marked(
    provider, team
):
    sam = _agent(provider, writes=True)
    _record(sam, DESK, "Priya Shah", order="FE-2041")
    _in_turn(sam, DESK, [TEAM])

    found = _tool(sam, "entity_memory_lookup")(name="Spring Sale 2027")
    assert found["matches"] == []
    (elsewhere,) = found["matches_in_other_memories"]
    assert elsewhere["memory_id"] == TEAM and elsewhere["read_only"] is True
    assert elsewhere["attributes"] == {"end_date": "12 March 2027"}

    own = _tool(sam, "entity_memory_lookup")(name="Priya Shah")
    assert own["matches"][0]["attributes"] == {"order": "FE-2041"}
    assert "matches_in_other_memories" not in own

    _in_turn(sam, DESK, [])
    assert "matches_in_other_memories" not in _tool(sam, "entity_memory_lookup")(
        name="Spring Sale 2027"
    )


def test_a_write_never_reaches_or_copies_another_memorys_record(provider, team):
    """Saving it here would leave a private copy that disagrees with the
    team's, with the user told the record was updated."""
    sam = _agent(provider, writes=True)
    _in_turn(sam, DESK, [TEAM])
    upsert = _tool(sam, "entity_memory_upsert")
    team_id = _rows(provider, MemoryType.ENTITY_MEMORY, TEAM)[0]["entity_id"]
    before = _snapshot(provider, TEAM)

    for selector in ({"name": "Spring Sale 2027"}, {"entity_id": team_id}):
        with pytest.raises(ValueError, match=f"belongs to the memory '{TEAM}'"):
            upsert(attributes=[{"name": "end_date", "value": "31 March"}], **selector)
    assert _snapshot(provider, TEAM) == before
    assert not _rows(provider, MemoryType.ENTITY_MEMORY, DESK)

    # A record of its own, under a name of its own, is saved here as usual.
    upsert(name="Priya Shah", attributes=[{"name": "order", "value": "FE-2041"}])
    assert [r["name"] for r in _rows(provider, MemoryType.ENTITY_MEMORY, DESK)] == [
        "Priya Shah"
    ]
    assert _snapshot(provider, TEAM) == before

    # A name this memory already holds is its own, whatever the team has.
    _record(sam, DESK, "Spring Sale 2027", note="private note")
    upsert(name="Spring Sale 2027", attributes=[{"name": "note", "value": "changed"}])
    assert _snapshot(provider, TEAM) == before


# --- over MCP --------------------------------------------------------------


def test_the_mcp_turn_passes_the_memories_and_refuses_a_bad_list():
    from memorizz.mcp_server.runtime import MemorizzServerError, _other_memories

    assert _other_memories(None) == {}
    assert _other_memories([]) == {"also_recall_from": []}
    assert _other_memories([TEAM, " ops ", TEAM]) == {"also_recall_from": [TEAM, "ops"]}
    for bad in (TEAM, [""], [TEAM] * 0 + ["x"] * 65, {"a": 1}):
        with pytest.raises(MemorizzServerError) as error:
            _other_memories(bad)
        assert error.value.code == "invalid_also_recall_from"


def test_the_mcp_turn_runs_in_one_memory_and_reads_the_ones_named(tmp_path):
    from types import SimpleNamespace

    from memorizz.approval import SQLiteApprovalStore
    from memorizz.mcp_server.runtime import (
        MemorizzMCPServerConfig,
        MemorizzRuntime,
        MemorizzServerError,
    )
    from tests.unit.test_mcp_server import _FakeAgent, _FakeAgentProvider, _identity

    agent = _FakeAgent()
    runtime = MemorizzRuntime(
        MemorizzMCPServerConfig(allow_writes=True, allow_agent_execution=True),
        provider=_FakeAgentProvider(agent),
        session_builder=lambda **_kwargs: SimpleNamespace(agent=agent),
        approval_store=SQLiteApprovalStore(tmp_path / "approvals.sqlite3"),
    )
    alice = _identity("alice")

    plain = runtime.execute_agent("hello", alice, memory_id=DESK)
    assert "also_recall_from" not in agent.calls[-1][1]  # the agent's own setting
    assert "also_recall_from" not in plain

    reading = runtime.execute_agent(
        "hello", alice, memory_id=DESK, also_recall_from=[TEAM]
    )
    assert agent.calls[-1][1]["memory_id"] == DESK
    assert agent.calls[-1][1]["also_recall_from"] == [TEAM]
    assert (reading["memory_id"], reading["also_recall_from"]) == (DESK, [TEAM])

    with pytest.raises(MemorizzServerError, match="list of memory IDs"):
        runtime.execute_agent("hello", alice, also_recall_from=TEAM)


# --- in the console --------------------------------------------------------


def test_the_playground_reads_the_named_memories_before_its_own_chats(provider):
    from memorizz.ui.routers import playground

    agent = _agent(provider).with_also_recall_from([TEAM])
    agent.memory_ids = ["chat-a", "chat-b"]
    assert playground._playground_recall_policy(agent, "chat-b").also_recall_from == (
        TEAM,
        "chat-a",
    )
    # With no other chat yet, the named memory is still read.
    agent.memory_ids = ["chat-b"]
    assert playground._playground_recall_policy(agent, "chat-b").also_recall_from == (
        TEAM,
    )


def test_the_settings_form_saves_the_memories_an_agent_also_reads(provider):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from memorizz.ui import state
    from memorizz.ui.app import create_app

    provider.store_memagent(MemAgentModel(agent_id="agent-1", name="Sam"))
    url = "/agents/agent-1/playground"

    def saved():
        return provider.retrieve_memagent("agent-1").retrieval_policy or {}

    with patch.dict(state._state, {"provider": provider}):
        client = TestClient(create_app(), follow_redirects=False)
        assert 'id="cfg-also-recall-from"' in client.get(url).text
        form = {"recall_across_present": "1", "recall_across": "1"}
        form.update(also_recall_from_present="1")

        client.post(
            url + "/config",
            data={**form, "also_recall_from": "fern-ember\nops, fern-ember"},
        )
        assert saved().get("also_recall_from") == ["fern-ember", "ops"]
        page = client.get(url).text
        assert ">fern-ember\nops</textarea>" in page

        overview = client.get("/api/agents/agent-1/memory-overview").json()
        assert overview["also_recall_from"] == ["fern-ember", "ops"]
        assert overview["also_recall_active"] is True

        # Kept apart: the names stay saved, and are not read.
        client.post(
            url + "/config",
            data={"recall_across_present": "1", "also_recall_from_present": "1"},
        )
        assert saved().get("also_recall_from") == ["fern-ember", "ops"]
        assert saved().get("conversation_scope") == "thread"
        assert (
            client.get("/api/agents/agent-1/memory-overview").json()[
                "also_recall_active"
            ]
            is False
        )

        client.post(url + "/config", data={**form, "also_recall_from": ""})
        assert "also_recall_from" not in saved()


# --- from the command line -------------------------------------------------


def test_the_cli_sets_and_clears_the_memories_an_agent_also_reads(
    tmp_path, monkeypatch
):
    from typer.testing import CliRunner

    from memorizz.cli.app import app

    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MEMORIZZ_MEMORY_PROVIDER", "filesystem")
    runner = CliRunner()

    def agent_of(*args):
        result = runner.invoke(app, ["agents", *args, "--json"])
        assert result.exit_code == 0, result.output
        return json.loads(result.output.strip().splitlines()[-1])["agent"]

    made = agent_of(
        "create", "--name", "Sam", "--no-llm", "--memory-id", DESK,
        "--also-recall-from", TEAM,
    )  # fmt: skip
    assert (made["memory_ids"], made["also_recall_from"]) == ([DESK], [TEAM])

    agent_id = made["agent_id"]
    both = agent_of(
        "update", agent_id, "--also-recall-from", TEAM, "--also-recall-from", "ops"
    )
    assert both["also_recall_from"] == [TEAM, "ops"]
    assert agent_of("update", agent_id, "--name", "Sam B")["also_recall_from"] == [
        TEAM,
        "ops",
    ]
    assert (
        agent_of("update", agent_id, "--also-recall-from", "")["also_recall_from"] == []
    )
