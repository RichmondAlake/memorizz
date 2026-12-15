# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""What only a real Oracle shows: run these after changing the Oracle provider.

    MEMORIZZ_TEST_ORACLE_USER=... MEMORIZZ_TEST_ORACLE_PASSWORD=... \\
    MEMORIZZ_TEST_ORACLE_DSN=127.0.0.1:1529/FREEPDB1 \\
    pytest tests/integration/test_oracle_live.py -m integration

They skip without those variables. Rows are tagged ``memorizz-live-test`` and
removed. Embeddings are stubbed to the size of the schema's persona vectors
(MEMORIZZ_TEST_ORACLE_DIMENSIONS overrides).
"""

from __future__ import annotations

import os
import uuid

import pytest

pytestmark = pytest.mark.integration

ENV = ("USER", "PASSWORD", "DSN")
settings = {name: os.environ.get(f"MEMORIZZ_TEST_ORACLE_{name}") for name in ENV}
if not all(settings.values()):
    pytest.skip(
        "Needs MEMORIZZ_TEST_ORACLE_USER, _PASSWORD and _DSN", allow_module_level=True
    )

oracledb = pytest.importorskip("oracledb")

TAG = "memorizz-live-test"


def _dimensions() -> int:
    """The size of the schema's persona vectors. A schema these tests create
    takes the test suite's one-dimension stub; an existing one is usually 768.
    MEMORIZZ_TEST_ORACLE_DIMENSIONS overrides."""
    if os.environ.get("MEMORIZZ_TEST_ORACLE_DIMENSIONS"):
        return int(os.environ["MEMORIZZ_TEST_ORACLE_DIMENSIONS"])
    _provider().close()  # creates the tables of a new schema
    with oracledb.connect(
        user=settings["USER"], password=settings["PASSWORD"], dsn=settings["DSN"]
    ) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT vector_info FROM user_tab_columns "
            "WHERE table_name = 'PERSONAS' AND data_type = 'VECTOR'"
        )
        row = cursor.fetchone()
    size = str(row[0] if row else "").partition("(")[2].partition(",")[0]
    return int(size) if size.isdigit() else 768


def _provider():
    from memorizz.memory_provider.oracle.provider import OracleConfig, OracleProvider

    return OracleProvider(
        OracleConfig(
            user=settings["USER"],
            password=settings["PASSWORD"],
            dsn=settings["DSN"],
            lazy_vector_indexes=True,
            in_database_embedding=False,
        )
    )


@pytest.fixture()
def provider(monkeypatch):
    monkeypatch.setattr(
        "memorizz.long_term.semantic.persona.persona.get_embedding",
        lambda text, **kwargs: [0.1] * _dimensions(),
    )
    store = _provider()
    yield store
    with oracledb.connect(
        user=settings["USER"], password=settings["PASSWORD"], dsn=settings["DSN"]
    ) as connection:
        cursor = connection.cursor()
        cursor.execute("DELETE FROM personas WHERE name = :tag", {"tag": TAG})
        cursor.execute("DELETE FROM automation_jobs WHERE name = :tag", {"tag": TAG})
        connection.commit()


def _agent(provider):
    from memorizz.long_term.semantic.persona.persona import Persona
    from memorizz.memagent import MemAgent

    agent = MemAgent(
        name=TAG,
        llm_config={"provider": "ollama", "model": "qwen2.5:7b"},
        memory_provider=provider,
        memory_ids=[TAG],
        persona=Persona(name=TAG, role="Harbour pilot", goals="Help."),
        persona_learning={"every_n_turns": 7},
    )
    agent.save()
    return agent


def test_a_persona_keeps_its_history_through_a_reload_and_a_save(provider):
    from memorizz.memagent import MemAgent

    agent = _agent(provider)
    try:
        persona = provider.retrieve_memagent(agent.agent_id).persona
        persona.update({"goals": "Help ships."}, {"reason": "test"}, provider)

        reloaded = MemAgent.load(agent.agent_id, memory_provider=_provider())
        reloaded.save()

        stored = _provider().retrieve_memagent(agent.agent_id)
        assert stored.persona.version == 2
        assert len(stored.persona.evolution_history) == 1
        assert stored.persona_learning["every_n_turns"] == 7
    finally:
        provider.delete_memagent(agent.agent_id)


def test_a_replaced_persona_doesnt_come_back(provider):
    from memorizz.long_term.semantic.persona.persona import Persona
    from memorizz.memagent import MemAgent

    agent = _agent(provider)
    try:
        first = provider.retrieve_memagent(agent.agent_id).persona.persona_id
        agent.set_persona(Persona(name=TAG, goals="Replacement."), save=False)
        agent.save()

        loaded = MemAgent.load(agent.agent_id, memory_provider=_provider())
        current = loaded.persona_manager.current_persona
        assert current.persona_id != first
        assert "Replacement." in current.goals
        with oracledb.connect(
            user=settings["USER"], password=settings["PASSWORD"], dsn=settings["DSN"]
        ) as connection:
            cursor = connection.cursor()
            cursor.execute(
                "SELECT agent_id FROM personas WHERE persona_id = :id", {"id": first}
            )
            assert cursor.fetchone()[0] is None
    finally:
        provider.delete_memagent(agent.agent_id)


def test_a_save_doesnt_undo_a_change_made_elsewhere(provider):
    from memorizz.memagent import MemAgent, persistence

    running = _agent(provider)
    try:
        other = _provider()
        persona = other.retrieve_memagent(running.agent_id).persona
        persona.update({"goals": "Changed elsewhere."}, {"reason": "ui"}, other)
        persistence.update_agent_record(other, running.agent_id, persona=persona)

        running.save()

        stored = MemAgent.load(running.agent_id, memory_provider=_provider())
        current = stored.persona_manager.current_persona
        assert current.goals == "Changed elsewhere."
        assert current.version == 2
    finally:
        provider.delete_memagent(running.agent_id)


def test_persona_learning_state_is_kept_on_the_record(provider):
    from memorizz.memagent import persistence

    agent = _agent(provider)
    try:
        persistence.update_agent_record(
            provider,
            agent.agent_id,
            persona_learning_state={"reviews": [{"code": "x" * 500}] * 100},
        )
        agent.save()
        state = _provider().retrieve_memagent(agent.agent_id).persona_learning_state
        assert len(state["reviews"]) == 100
    finally:
        provider.delete_memagent(agent.agent_id)


def test_a_job_can_be_read_whichever_way_its_time_was_stored(provider):
    from memorizz.automation.models import AutomationJob
    from memorizz.automation.schedule import compute_next_run_at, utcnow
    from memorizz.automation.store.oracle import OracleAutomationStore

    store = OracleAutomationStore(provider)
    now = utcnow()
    new = store.create_job(
        AutomationJob(
            job_id=str(uuid.uuid4()),
            agent_id=TAG,
            name=TAG,
            schedule_type="one_shot",
            interval_seconds=1500,
            timezone="UTC",
            next_run_at=compute_next_run_at(
                schedule_type="one_shot",
                cron_expr=None,
                interval_seconds=1500,
                tz_name="UTC",
                after_utc=now,
            ),
            action_type="agent_query",
            action_config={"query_template": "hello"},
        )
    )
    assert 1490 < (new.next_run_at - now).total_seconds() < 1510

    # What the code wrote before it used an offset: thin mode can't fetch it.
    old_id = str(uuid.uuid4())
    with oracledb.connect(
        user=settings["USER"], password=settings["PASSWORD"], dsn=settings["DSN"]
    ) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "INSERT INTO automation_jobs (job_id, agent_id, name, enabled, "
            "schedule_type, timezone, next_run_at, misfire_policy, "
            "max_run_seconds, retry_max_attempts, retry_backoff_seconds, action_type) "
            "VALUES (:job, :tag, :tag, 1, 'one_shot', 'UTC', "
            "FROM_TZ(TIMESTAMP '2026-01-01 08:30:00', 'UTC'), 'skip', 900, 1, 60, "
            "'agent_query')",
            {"job": old_id, "tag": TAG},
        )
        connection.commit()
    old = store.get_job(old_id)
    assert old.next_run_at.isoformat() == "2026-01-01T08:30:00+00:00"
    claimed = store.claim_due_jobs("worker", utcnow(), 5, 60)
    assert old_id in [job.job_id for job in claimed]


def _tagged_rows(table: str, where: str = "name LIKE :tag") -> int:
    with oracledb.connect(
        user=settings["USER"], password=settings["PASSWORD"], dsn=settings["DSN"]
    ) as connection:
        cursor = connection.cursor()
        cursor.execute(
            f"SELECT COUNT(*) FROM {table} WHERE {where}", {"tag": f"{TAG}%"}
        )
        return int(cursor.fetchone()[0])


def _delete_tagged(table: str, where: str = "name LIKE :tag") -> None:
    with oracledb.connect(
        user=settings["USER"], password=settings["PASSWORD"], dsn=settings["DSN"]
    ) as connection:
        connection.cursor().execute(
            f"DELETE FROM {table} WHERE {where}", {"tag": f"{TAG}%"}
        )
        connection.commit()


def test_an_authored_skill_is_stored_once_the_agent_has_a_row(provider, monkeypatch):
    """A skill row points at its agent's row (fk_skillbox_agent), which a new
    agent does not have yet: the skill waits for the save."""
    from memorizz.memagent import MemAgent

    monkeypatch.setattr(
        "memorizz.long_term.procedural.skillbox.skill.get_embedding",
        lambda text, **kwargs: [0.1] * _dimensions(),
    )
    agent = MemAgent(
        name=TAG,
        llm_config={"provider": "ollama", "model": "qwen2.5:7b"},
        memory_provider=provider,
        auto_register=False,
        authored_skills=[
            {
                "name": f"{TAG}-refund-check",
                "description": "Check a refund request",
                "content": "Ask for the order number first.",
            }
        ],
    )
    try:
        assert len(agent._pending_authored_skills) == 1
        assert _tagged_rows("skillbox") == 0

        agent.save()

        assert agent._pending_authored_skills == []
        assert _tagged_rows("skillbox") == 1
    finally:
        provider.delete_memagent(agent.agent_id)
        _delete_tagged("skillbox")


def test_an_embedding_provider_object_is_accepted(monkeypatch):
    import memorizz.embeddings as embeddings
    from memorizz.embeddings import BaseEmbeddingProvider, EmbeddingManager
    from memorizz.memory_provider.oracle.provider import OracleConfig, OracleProvider

    size = _dimensions()

    class Stub(BaseEmbeddingProvider):
        def get_embedding(self, text, **kwargs):
            return [0.1] * size

        def get_dimensions(self):
            return size

        def get_default_model(self):
            return "stub"

    monkeypatch.setattr(
        embeddings, "_global_embedding_manager", embeddings._global_embedding_manager
    )
    store = OracleProvider(
        OracleConfig(
            user=settings["USER"],
            password=settings["PASSWORD"],
            dsn=settings["DSN"],
            lazy_vector_indexes=True,
            in_database_embedding=False,
            embedding_provider=Stub(),
        )
    )
    try:
        assert isinstance(store._embedding_provider, EmbeddingManager)
        assert store._embedding_provider.get_provider_info()["dimensions"] == size
    finally:
        store.close()


def lookup_fare(city: str) -> str:
    """Look up the fare to a city."""
    return city


def test_tools_and_personas_registered_again_add_no_rows(provider):
    from memorizz.long_term.procedural.toolbox import Toolbox
    from memorizz.long_term.semantic.persona.persona import Persona

    try:
        for _ in range(3):
            Toolbox.from_functions(
                [lookup_fare], memory_provider=provider, user_id=f"{TAG}-user"
            )
            Persona(name=f"{TAG} twice", goals="Help.").store_persona(provider)

        assert _tagged_rows("toolbox", "user_id LIKE :tag") == 1
        assert _tagged_rows("personas") == 1
    finally:
        _delete_tagged("toolbox", "user_id LIKE :tag")
        _delete_tagged("personas")


def test_a_search_for_one_agent_finds_the_tools_no_agent_owns(provider, monkeypatch):
    """A toolbox handed to an agent that already had rows of its own (its
    built-ins, after a save) was never found by meaning: the search matched
    the agent's id exactly and left out the rows no agent owns."""
    from memorizz.enums import MemoryType
    from memorizz.long_term.procedural.toolbox import Toolbox
    from memorizz.memagent import MemAgent

    vector = [0.1] * _dimensions()
    monkeypatch.setattr(
        "memorizz.embeddings.get_embedding", lambda text, **kwargs: list(vector)
    )

    def saved(name):
        # A tool row's agent has to exist (FK_TOOLBOX_AGENT).
        agent = MemAgent(
            name=name,
            llm_config={"provider": "ollama", "model": "qwen2.5:7b"},
            memory_provider=provider,
        )
        agent.save()
        return agent.agent_id

    agent_id, someone_else = saved(f"{TAG}-finds"), saved(f"{TAG}-someone-else")
    owners = {"own": agent_id, "shared": None, "other": someone_else}
    try:
        for kind, owner in owners.items():
            provider.store(
                {
                    "tool_id": f"{TAG}_{kind}",
                    "name": f"{TAG}_{kind}",
                    "description": "Look up the fare to a city.",
                    "agent_id": owner,
                    "embedding": vector,
                },
                memory_store_type=MemoryType.TOOLBOX,
            )
        found = {
            row["name"]
            for row in Toolbox(memory_provider=provider).get_most_similar_tools(
                "the fare to Lisbon", limit=50, agent_id=agent_id
            )
        }
        assert f"{TAG}_own" in found and f"{TAG}_shared" in found
        assert f"{TAG}_other" not in found
    finally:
        _delete_tagged("toolbox")
        for saved_id in (agent_id, someone_else):
            provider.delete_memagent(saved_id, cascade=True)


def test_an_agent_saved_again_keeps_one_persona_row(provider):
    """Each start builds the persona again under a new id; the save used to
    add a row for it every time."""
    ids = set()
    for _ in range(3):
        agent = _agent(provider)
        ids.add(agent.persona_manager.configuration_persona.persona_id)

    assert len(ids) == 1
    assert _tagged_rows("personas") == 1


def test_two_agents_with_one_persona_definition_each_keep_theirs(provider):
    """The second agent used to take the first one's row, which then loaded
    with no persona."""
    from memorizz.long_term.semantic.persona.persona import Persona
    from memorizz.memagent import MemAgent

    def build(name):
        agent = MemAgent(
            name=name,
            llm_config={"provider": "ollama", "model": "qwen2.5:7b"},
            memory_provider=provider,
        )
        agent.set_persona(Persona(name=f"{TAG} twin", goals="Greet people."))
        agent.save()
        return agent

    agents = []
    try:
        agents = [build(f"{TAG}-twin-a"), build(f"{TAG}-twin-b")]
        for agent in agents:
            loaded = MemAgent.load(agent.agent_id, memory_provider=provider)
            persona = loaded.persona_manager.configuration_persona
            assert persona is not None and persona.goals == "Greet people."
        assert _tagged_rows("personas") == 2
    finally:
        for agent in agents:
            provider.delete_memagent(agent.agent_id)
        _delete_tagged("personas")


def test_tool_rows_say_where_the_tool_comes_from(provider):
    from memorizz.long_term.procedural.toolbox import Toolbox
    from memorizz.memagent import MemAgent

    toolbox = Toolbox.from_functions(
        [lookup_fare], memory_provider=provider, user_id=f"{TAG}-user"
    )
    agent = MemAgent(
        name=f"{TAG}-tools",
        llm_config={"provider": "ollama", "model": "qwen2.5:7b"},
        memory_provider=provider,
        toolbox=toolbox,
    )
    try:
        agent.save()
        with oracledb.connect(
            user=settings["USER"], password=settings["PASSWORD"], dsn=settings["DSN"]
        ) as connection:
            cursor = connection.cursor()
            cursor.execute(
                "SELECT name, origin FROM toolbox "
                "WHERE agent_id = :agent_id OR user_id = :owner",
                {"agent_id": agent.agent_id, "owner": f"{TAG}-user"},
            )
            origin = dict(cursor.fetchall())
        assert origin["lookup_fare"] == "custom"
        assert origin["knowledge_base_lookup"] == "built_in"
        assert all(origin.values())
    finally:
        provider.delete_memagent(agent.agent_id, cascade=True)
        _delete_tagged("toolbox", "user_id LIKE :tag")


def test_the_chat_gets_the_trace_of_a_turn(provider, monkeypatch):
    """Oracle hands a trace record's content back parsed. The chat read it as
    text, so no turn showed its activity once the page was loaded again."""
    from memorizz.enums import MemoryType
    from memorizz.observability import ObservabilityStore
    from memorizz.ui import state
    from memorizz.ui.routers import playground

    memory_id = f"{TAG}-{uuid.uuid4().hex[:8]}"
    record = ObservabilityStore(provider).record_trace_bundle(
        trace_context={
            "agent_id": f"{TAG}-agent",
            "memory_id": memory_id,
            "thread_id": memory_id,
            "root_trace_id": str(uuid.uuid4()),
            "turn_id": str(uuid.uuid4()),
        },
        events=[
            {"trace_kind": "turn_start", "title": "Agent turn started"},
            {"trace_kind": "model_call", "title": "Model call"},
        ],
    )
    monkeypatch.setitem(state._state, "provider", provider)
    try:
        rows = playground._load_thread_trace_bundles(
            agent_id=f"{TAG}-agent", memory_id=memory_id
        )
        assert len(rows) == 1
        shown = playground._serialize_thread_message(rows[0])
        assert [event["trace_kind"] for event in shown["trace_events"]] == [
            "turn_start",
            "model_call",
        ]
    finally:
        provider.delete_by_id(record["record_id"], MemoryType.SHARED_MEMORY)
