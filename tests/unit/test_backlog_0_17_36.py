"""Bugs a course re-tested against 0.17.36 and found open or new.

A knowledge chunk's source, capability wording outside an app, a role's
stock text, the summary prompt, a reworded fact, a toolbox given to an agent
that already has rows, persona rows on save, where a tool row comes from, and
a refine cycle that does what its dry run showed.
"""

import shutil
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

import memorizz.embeddings as embeddings
from memorizz.enums import MemoryType
from memorizz.long_term.procedural.toolbox import Toolbox
from memorizz.long_term.semantic.persona import Persona
from memorizz.long_term.semantic.persona.role_type import RoleType
from memorizz.memagent import MemAgent
from memorizz.memory_provider import FileSystemConfig, FileSystemProvider

VECTOR = [1.0, 0.0, 0.0, 0.0]


@pytest.fixture()
def work_dir():
    path = Path(tempfile.mkdtemp(prefix="memorizz-backlog36-"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    for target in (
        "memorizz.embeddings.get_embedding",
        "memorizz.long_term.semantic.persona.persona.get_embedding",
        "memorizz.long_term.procedural.toolbox.toolbox.get_embedding",
    ):
        monkeypatch.setattr(target, lambda text, **kwargs: list(VECTOR))
    monkeypatch.setenv("MEMORIZZ_IMPORTANCE_RATER", "heuristic")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    kept = embeddings._global_embedding_manager
    yield
    embeddings._global_embedding_manager = kept


class _Embedder:
    def get_embedding(self, text: str, **kwargs) -> List[float]:
        return list(VECTOR)


class _Model:
    """A chat model that answers "ok" and keeps what it was sent."""

    model = "stub"

    def __init__(self) -> None:
        self.seen: List[str] = []

    def generate(self, messages, tools=None, **kwargs):
        self.seen.append(str(messages))
        return "ok"

    def generate_text(self, prompt: str, instructions: Optional[str] = None) -> str:
        return "{}"

    def get_config(self) -> Dict[str, Any]:
        return {"provider": "openai", "model": "stub"}

    def get_context_window_tokens(self):
        return 32768

    def get_last_usage(self):
        return None


def _provider(work_dir: Path) -> FileSystemProvider:
    return FileSystemProvider(
        FileSystemConfig(
            root_path=work_dir / "memory",
            embedding_provider=_Embedder(),
            use_faiss=False,
            lazy_vector_indexes=True,
        )
    )


def _agent(work_dir: Path, **kwargs) -> MemAgent:
    kwargs.setdefault("model", _Model())
    if "memory_provider" not in kwargs:
        kwargs["memory_provider"] = _provider(work_dir)
    kwargs.setdefault("agent_id", "agent-1")
    kwargs.setdefault("auto_register", False)
    return MemAgent(**kwargs)


def flight_price(origin: str, destination: str) -> str:
    """Look up the cheapest flight price between two cities."""
    return "120"


# 9. Where a knowledge chunk came from ----------------------------------------


@pytest.mark.unit
def test_a_knowledge_chunk_reaches_the_model_with_its_source(work_dir):
    url = "https://example.com/visa-rules"
    model = _Model()
    agent = _agent(work_dir, model=model)
    agent.save()
    agent.add_knowledge(
        "UK travellers can stay in Portugal 90 days in any 180 without a visa.",
        namespace="visa",
        metadata={"url": url, "title": "Portugal visa rules"},
    )

    lookup = agent.tool_manager.get_tool_callable("knowledge_base_lookup")
    match = lookup(query="How long can I stay in Portugal?")["matches"][0]
    assert match["url"] == url and match["title"] == "Portugal visa rules"

    agent.run("How long can a UK traveller stay in Portugal without a visa?")
    assert any(f"source: Portugal visa rules, {url}" in seen for seen in model.seen)


@pytest.mark.unit
def test_a_row_without_a_source_gains_none():
    from memorizz.memagent.utils.context_dedup import reference_label, source_reference

    assert source_reference({"content": "x", "namespace": "n"}) == {}
    assert reference_label({}) == ""
    # Nested, as a store with one metadata column keeps it, also as text.
    assert source_reference({"metadata": '{"source_url": "https://a.example"}'}) == {
        "url": "https://a.example"
    }


# 12. Capability wording outside an app ---------------------------------------


@pytest.mark.unit
def test_outside_an_app_the_agent_promises_no_button(work_dir):
    agent = _agent(work_dir)
    ask = agent.tool_manager.get_tool_callable("request_capability")

    said = ask(capability="web_search", reason="look something up")["message"]

    assert "isn't set up" in said
    assert "button" not in said and "connect it now" not in said
    assert "from the app" not in agent._build_system_prompt()


@pytest.mark.unit
def test_capability_requests_can_be_switched_off(work_dir):
    provider = _provider(work_dir)
    agent = _agent(work_dir, memory_provider=provider, capability_requests=False)

    assert "request_capability" not in agent.tool_manager.list_tools()
    assert "Capabilities not enabled" not in agent._build_system_prompt()
    assert agent._suggest_capabilities(SimpleNamespace(), "search the web") == []

    agent.save()
    loaded = MemAgent.load("agent-1", memory_provider=provider, model=_Model())
    assert loaded.capability_requests is False
    assert "request_capability" not in loaded.tool_manager.list_tools()

    loaded.with_capability_requests(True)
    assert "request_capability" in loaded.tool_manager.list_tools()
    loaded.with_capability_requests(False)
    assert "request_capability" not in loaded.tool_manager.list_tools()


@pytest.mark.unit
def test_an_mcp_refusal_outside_a_stream_keeps_its_result(work_dir):
    agent = _agent(work_dir)
    refused = {"error_code": "authorization_required", "error": "sign in"}

    assert agent._mcp_result("notion", dict(refused)) == refused


# 13. A role's stock text ------------------------------------------------------


@pytest.mark.unit
def test_a_role_does_not_speak_in_front_of_the_author():
    persona = Persona(
        name="Guide",
        role=RoleType.ASSISTANT,
        goals="Help the traveler compare trips.",
        background="A careful travel researcher.",
    )

    assert persona.goals == "Help the traveler compare trips."
    assert persona.background == "A careful travel researcher."
    # Left empty, the role still fills the field.
    assert Persona(name="Guide", role=RoleType.ASSISTANT).goals.startswith("Assist")


# 17. The summary prompt -------------------------------------------------------


@pytest.mark.unit
def test_the_summary_prompt_suits_a_task_agent(work_dir):
    from memorizz.memagent.managers.memory_manager import MemoryManager

    model = _Model()
    MemoryManager(_provider(work_dir)).compress_memories_with_llm(
        [{"role": "user", "content": "Book me a flight to Lisbon on 3 May."}],
        model=model,
    )

    prompt = model.seen[-1]
    assert "Emotionally" not in prompt
    assert "decided" in prompt and "Book me a flight to Lisbon" in prompt


# 20. A fact the extractor reworded --------------------------------------------


@pytest.mark.unit
def test_a_reworded_value_still_rests_on_its_quote():
    from memorizz.learning.consolidation import _value_rests_on

    quote = "a hotel room i can cancel for a refund"
    assert _value_rests_on("refundable cancellation", quote)
    assert _value_rests_on("hotel room", quote)
    # Words that are not in the quote in any form are still turned away.
    assert not _value_rests_on("window seat", "i always want an aisle")
    # A number has to match exactly.
    assert not _value_rests_on("9000", "my budget is 900 gbp")
    assert _value_rests_on("900 GBP", "my budget is 900 gbp")


@pytest.mark.unit
def test_both_facts_of_one_sentence_are_kept():
    from memorizz.memagent.memory_routing import extract_memories

    text = "I always want an aisle seat, and a hotel room I can cancel for a refund."
    reply = (
        '{"facts": [{"entity": "user", "entity_type": "person", "kind": '
        '"preference", "attribute": "seat_preference", "value": "aisle seat", '
        '"evidence": "I always want an aisle seat"}, {"entity": "user", '
        '"entity_type": "person", "kind": "preference", "attribute": '
        '"hotel_room_preference", "value": "refundable cancellation", '
        '"evidence": "a hotel room I can cancel for a refund"}], "procedures": []}'
    )

    found = extract_memories(text, lambda prompt: reply, [])

    assert [fact["attribute"] for fact in found["facts"]] == [
        "seat_preference",
        "hotel_room_preference",
    ]


# 38. A toolbox given to an agent that already has rows ------------------------


class _ExactAgentStore:
    """A store that matches the agent's id exactly, as Oracle, MongoDB and
    the file store's index do: ``agent_id=None`` means "no owner"."""

    def __init__(self, rows: List[Dict[str, Any]]) -> None:
        self.rows = rows

    def retrieve_by_query(
        self, query, memory_store_type=None, limit=1, user_id=None, agent_id=None
    ):
        return [row for row in self.rows if row.get("agent_id") == agent_id][:limit]


@pytest.mark.unit
def test_a_search_for_one_agent_finds_the_shared_toolbox_rows():
    store = _ExactAgentStore(
        [
            # The agent's own row, as a save mirrors its built-ins.
            {"_id": "1", "name": "expand_summary", "agent_id": "agent-1", "score": 0.5},
            {"_id": "2", "name": "another_agents", "agent_id": "agent-2", "score": 0.9},
            # No owner: what Toolbox.from_functions registers.
            {"_id": "3", "name": "flight_price", "agent_id": None, "score": 0.8},
        ]
    )

    found = Toolbox(memory_provider=store).get_most_similar_tools(
        "cheapest flight to Lisbon", limit=10, agent_id="agent-1"
    )

    assert [row["name"] for row in found] == ["flight_price", "expand_summary"]


@pytest.mark.unit
def test_rows_of_two_searches_come_closest_first_and_once():
    from memorizz.long_term.procedural.toolbox.toolbox import _closest_first

    merged = _closest_first(
        [{"_id": "a", "score": 0.4}, {"_id": "b", "score": 0.9}],
        [{"_id": "b", "score": 0.9}, {"_id": "c", "score": 0.7}, {"_id": "d"}],
    )

    assert [row["_id"] for row in merged] == ["b", "c", "a", "d"]


# 39. Persona rows on save -----------------------------------------------------


def _guide() -> Persona:
    return Persona(name="Guide", role=RoleType.ASSISTANT, goals="Compare trips.")


@pytest.mark.unit
def test_the_same_persona_saved_again_keeps_its_id(work_dir):
    provider = _provider(work_dir)

    first = _agent(work_dir, memory_provider=provider, persona=_guide())
    first.save()
    again = _agent(work_dir, memory_provider=provider, persona=_guide())
    again.save()

    kept = first.persona_manager.configuration_persona.persona_id
    assert again.persona_manager.configuration_persona.persona_id == kept

    # A reworded persona is a replacement and gets an id of its own.
    changed = _agent(
        work_dir,
        memory_provider=provider,
        persona=Persona(name="Guide", goals="Sell upgrades."),
    )
    changed.save()
    assert changed.persona_manager.configuration_persona.persona_id != kept


@pytest.mark.unit
def test_a_persona_row_of_another_agent_is_not_taken(work_dir):
    provider = _provider(work_dir)
    theirs = _guide()
    storage_id = theirs.store_persona(provider)
    # As a store with persona rows of their own links one to its agent.
    provider.update_by_id(storage_id, {"agent_id": "agent-a"}, MemoryType.PERSONAS)

    agent = _agent(work_dir, memory_provider=provider, agent_id="agent-b")
    agent.set_persona(_guide())  # adopts the identical row
    assert agent.persona_manager.configuration_persona.persona_id == theirs.persona_id

    agent.save()

    mine = agent.persona_manager.configuration_persona
    assert mine.persona_id != theirs.persona_id
    row = provider.retrieve_by_id(storage_id, MemoryType.PERSONAS)
    assert row["agent_id"] == "agent-a"


# 40. Where a tool row comes from ----------------------------------------------


@pytest.mark.unit
def test_tool_rows_say_where_the_tool_comes_from(work_dir):
    provider = _provider(work_dir)
    toolbox = Toolbox.from_functions([flight_price], memory_provider=provider)
    agent = _agent(work_dir, memory_provider=provider, toolbox=toolbox)
    agent.save()

    rows = provider.list_all(MemoryType.TOOLBOX)
    origin = {row["name"]: row.get("origin") for row in rows}

    assert origin["flight_price"] == "custom"
    assert origin["knowledge_base_lookup"] == "built_in"
    assert all(origin.values())
    custom = [row["name"] for row in rows if row.get("origin") == "custom"]
    assert set(custom) == {"flight_price"}


@pytest.mark.unit
def test_an_mcp_tool_is_neither_built_in_nor_custom():
    from memorizz.long_term.procedural.toolbox.indexing import tool_origin

    assert tool_origin(None, {"source": "mcp", "name": "notion__search"}) == "mcp"
    assert tool_origin(None, {"tool_type": "mcp_tool"}) == "mcp"
    assert tool_origin(flight_price) == "custom"
    assert tool_origin(None, {"origin": "built_in"}) == "built_in"


# The refine cycle and its dry run ---------------------------------------------


class _Consolidating:
    """An agent as the consolidation job sees it: each plan picks another
    fact, as a model asked twice can."""

    agent_id = "agent-1"
    memory_provider = object()

    def __init__(self) -> None:
        self._upkeep_lock = threading.RLock()
        self._consolidation_state = {
            ("trip", None): {"threads": {"t1"}, "since": 1.0, "turns": 2}
        }
        self.memory_consolidation = SimpleNamespace(auto_apply=True)
        self.planned = 0
        self.applied: List[str] = []

    def plan_memory_consolidation(self, memory, **kwargs):
        from memorizz.learning.consolidation import ConsolidationOp, ConsolidationPlan
        from memorizz.learning.refine import _FACT_KINDS

        self.planned += 1
        op = ConsolidationOp(
            kind=sorted(_FACT_KINDS)[0],
            memory_type="entity_memory",
            target_id="",
            reason="stated",
            details={
                "entity": "user",
                "attribute": f"fact_{self.planned}",
                "value": "yes",
                "evidence": "said so",
            },
        )
        return ConsolidationPlan(
            plan_id=f"plan-{self.planned}", memory_id=memory, user_id=None, ops=(op,)
        )

    def _keep_consolidation_plan(self, plan) -> None:
        pass

    def _drop_consolidation_plan(self, plan_id) -> None:
        pass

    def apply_memory_consolidation(self, plan, approved_by):
        self.applied.append(plan.ops[0].details["attribute"])
        return SimpleNamespace(applied={plan.ops[0].kind: 1}, errors=[])


def _consolidate(agent, dry_run: bool) -> List[str]:
    from memorizz.learning.refine import RefineCycle, RefineJob, RefineRun

    run = RefineRun(
        run_id="run", agent_id="agent-1", trigger="manual", started_at="now"
    )
    run.dry_run = dry_run
    jobs = {name: RefineJob(name) for name in ("entities", "stated_facts")}
    RefineCycle(agent)._consolidate(run, jobs, [("trip", None)])
    return [item["text"] for item in jobs["stated_facts"].items]


@pytest.mark.unit
def test_the_cycle_applies_what_its_dry_run_showed():
    agent = _Consolidating()

    shown = _consolidate(agent, dry_run=True)
    done = _consolidate(agent, dry_run=False)

    assert agent.planned == 1 and agent.applied == ["fact_1"]
    assert done == shown

    # The preview is used once: the next cycle plans for itself.
    _consolidate(agent, dry_run=False)
    assert agent.planned == 2


@pytest.mark.unit
def test_a_dry_run_is_not_reused_once_more_was_said():
    agent = _Consolidating()

    _consolidate(agent, dry_run=True)
    agent._consolidation_state[("trip", None)]["turns"] = 3
    _consolidate(agent, dry_run=False)

    assert agent.planned == 2 and agent.applied == ["fact_2"]


# A turn's activity in the chat, on Oracle --------------------------------------


class _ParsedContentStore:
    """Hands a trace record's content back already parsed, as Oracle does."""

    def __init__(self, records: List[Dict[str, Any]]) -> None:
        self.records = records

    def query_observability_records(self, memory_type, **filters):
        return {"items": [dict(record) for record in self.records]}


@pytest.mark.unit
def test_the_chat_reads_a_trace_record_whose_content_is_parsed(monkeypatch):
    import json

    from memorizz.ui import state
    from memorizz.ui.routers import playground

    payload = {
        "type": "trace_bundle",
        "record_type": "observability_trace_bundle",
        "agent_id": "agent-1",
        "memory_id": "trip-1",
        "events": [
            {"trace_kind": "turn_start", "root_trace_id": "root-1"},
            {"trace_kind": "model_call", "root_trace_id": "root-1"},
        ],
    }
    records = [
        # Oracle: a dict. The file store and MongoDB: text.
        {"_id": "a", "agent_id": "agent-1", "content": payload},
        {"_id": "b", "agent_id": "agent-1", "content": json.dumps(payload)},
        {"_id": "c", "agent_id": "agent-2", "content": dict(payload, agent_id="x")},
    ]
    monkeypatch.setitem(state._state, "provider", _ParsedContentStore(records))

    rows = playground._load_thread_trace_bundles(agent_id="agent-1", memory_id="trip-1")

    assert [row["_id"] for row in rows] == ["a", "b"]
    for row in rows:
        shown = playground._serialize_thread_message(row)
        assert shown["message_type"] == "trace_bundle"
        assert [e["trace_kind"] for e in shown["trace_events"]] == [
            "turn_start",
            "model_call",
        ]
