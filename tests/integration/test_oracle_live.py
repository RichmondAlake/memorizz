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
