"""Bugs found against 0.17.35 while a course was built on it.

Authored skills on a store that wants the agent saved first, an embedding
provider handed over as an object, ``memory_types=[]``, trace events in one
piece, ``set_persona`` after an evolved persona, tool and persona rows that
piled up on every start, the semantic cache beside a web tool, and an empty
summary result that says why.
"""

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

import memorizz.embeddings as embeddings
from memorizz.embeddings import (
    BaseEmbeddingProvider,
    EmbeddingManager,
    set_global_embedding_manager,
)
from memorizz.enums import MemoryType
from memorizz.long_term.procedural.toolbox import Toolbox
from memorizz.long_term.semantic.persona import Persona
from memorizz.memagent import MemAgent
from memorizz.memory_provider import FileSystemConfig, FileSystemProvider
from memorizz.tooling import governed_tool

VECTOR = [1.0, 0.0, 0.0, 0.0]


@pytest.fixture()
def work_dir():
    path = Path(tempfile.mkdtemp(prefix="memorizz-backlog-"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    for target in (
        "memorizz.embeddings.get_embedding",
        "memorizz.long_term.procedural.skillbox.skill.get_embedding",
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


def _provider(work_dir: Path, cls=FileSystemProvider) -> FileSystemProvider:
    return cls(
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


# 1. Authored skills -----------------------------------------------------------


class _SkillsNeedTheAgent(FileSystemProvider):
    """A store whose skill rows point at the agent's row, as Oracle's do."""

    def store(self, data=None, memory_store_type=None, *args, **kwargs):
        if memory_store_type == MemoryType.SKILLBOX and not self.retrieve_memagent(
            str((data or {}).get("agent_id") or "")
        ):
            raise RuntimeError("ORA-02291: parent key not found")
        return super().store(data, memory_store_type, *args, **kwargs)


SKILL = {
    "name": "refund-check",
    "description": "Check a refund request",
    "content": "Ask for the order number first.",
}


def _skill_names(agent: MemAgent) -> List[str]:
    return [skill.name for skill in agent.skillbox.list_skills()]


@pytest.mark.unit
def test_an_authored_skill_is_stored_once_the_agent_is_saved(work_dir):
    agent = _agent(
        work_dir,
        memory_provider=_provider(work_dir, _SkillsNeedTheAgent),
        authored_skills=[SKILL],
    )
    assert _skill_names(agent) == []  # refused: the agent has no row yet

    agent.save()

    assert _skill_names(agent) == ["refund-check"]
    assert agent._pending_authored_skills == []


@pytest.mark.unit
def test_the_first_turn_stores_an_authored_skill_too(work_dir):
    agent = _agent(
        work_dir,
        memory_provider=_provider(work_dir, _SkillsNeedTheAgent),
        authored_skills=[SKILL],
        auto_register=True,
    )

    agent.run("hello", memory_id="memory-1", thread_id="t1")

    assert _skill_names(agent) == ["refund-check"]


@pytest.mark.unit
def test_a_skill_the_store_keeps_refusing_fails_the_save(work_dir):
    class Refuses(FileSystemProvider):
        def store(self, data=None, memory_store_type=None, *args, **kwargs):
            if memory_store_type == MemoryType.SKILLBOX:
                raise RuntimeError("no room")
            return super().store(data, memory_store_type, *args, **kwargs)

    agent = _agent(
        work_dir, memory_provider=_provider(work_dir, Refuses), authored_skills=[SKILL]
    )

    with pytest.raises(RuntimeError, match="no room"):
        agent.save()


# 2. An embedding provider object ---------------------------------------------


class _Provider(BaseEmbeddingProvider):
    def get_embedding(self, text: str, **kwargs) -> List[float]:
        return list(VECTOR)

    def get_dimensions(self) -> int:
        return 4

    def get_default_model(self) -> str:
        return "tiny"


@pytest.mark.unit
def test_a_provider_object_becomes_the_global_manager():
    provider = _Provider({"api_key": "hidden", "batch_size": 8})

    manager = set_global_embedding_manager(provider)

    assert isinstance(manager, EmbeddingManager)
    assert manager.get_embedding("hello", input_type="query") == VECTOR
    info = manager.get_provider_info()
    assert info["model"] == "tiny" and info["dimensions"] == 4
    assert info["config"] == {"batch_size": 8}
    assert provider.get_provider_info()["provider"] == "_Provider"


@pytest.mark.unit
def test_a_built_in_provider_object_keeps_its_short_name():
    from memorizz.embeddings.huggingface import HuggingFaceEmbeddingProvider

    provider = HuggingFaceEmbeddingProvider.__new__(HuggingFaceEmbeddingProvider)
    provider.config = {}
    provider.get_dimensions = lambda: 384
    provider.get_default_model = lambda: "all-MiniLM-L6-v2"

    assert provider.get_provider_info()["provider"] == "huggingface"
    manager = EmbeddingManager.from_provider(provider)
    assert manager.get_provider_info()["provider"] == "huggingface"


@pytest.mark.unit
def test_a_file_store_wraps_a_provider_object(work_dir):
    store = FileSystemProvider(
        FileSystemConfig(
            root_path=work_dir / "memory",
            embedding_provider=_Provider(),
            use_faiss=False,
            lazy_vector_indexes=True,
        )
    )

    assert isinstance(store._embedding_provider, EmbeddingManager)


# 3. memory_types=[] -----------------------------------------------------------


@pytest.mark.unit
def test_an_empty_memory_type_list_keeps_no_conversation(work_dir):
    model = _Model()
    agent = _agent(work_dir, model=model, memory_types=[])

    agent.run("My dog is called Biscuit", memory_id="memory-1", thread_id="t1")
    agent.run("What is my dog called?", memory_id="memory-1", thread_id="t1")

    assert "Biscuit" not in model.seen[-1]
    assert agent.memory_provider.list_all(MemoryType.CONVERSATION_MEMORY) == []


@pytest.mark.unit
def test_an_agent_with_its_default_memory_still_keeps_the_conversation(work_dir):
    model = _Model()
    agent = _agent(work_dir, model=model)

    agent.run("My dog is called Biscuit", memory_id="memory-1", thread_id="t1")
    agent.run("What is my dog called?", memory_id="memory-1", thread_id="t1")

    assert "Biscuit" in model.seen[-1]


@pytest.mark.unit
def test_switching_a_memory_on_ends_the_stateless_agent(work_dir):
    agent = _agent(work_dir, memory_types=[])
    assert agent._memoryless

    agent.with_entity_memory(True)

    assert not agent._memoryless


# 4. One event per trace -------------------------------------------------------


@pytest.mark.unit
def test_a_host_can_take_each_trace_whole(work_dir):
    agent = _agent(work_dir)
    pieces: List[Dict[str, Any]] = []
    agent.set_stream_event_callback(pieces.append)
    agent._emit_stream_trace_chunks("tool_result", "Result", "x" * 2000, trace_id="t")
    assert len(pieces) == 5 and pieces[-1]["complete"] and pieces[1]["append"]

    whole: List[Dict[str, Any]] = []
    agent.set_stream_event_callback(whole.append, chunk_traces=False)
    agent._emit_stream_trace_chunks("tool_result", "Result", "x" * 2000, trace_id="t")

    assert len(whole) == 1
    assert whole[0]["content"] == "x" * 2000
    assert whole[0]["complete"] is True and whole[0]["append"] is False


# 5. set_persona after the persona evolved ------------------------------------


@pytest.mark.unit
def test_set_persona_puts_back_a_persona_that_evolved(work_dir):
    original = Persona(name="Guide", goals="Compare trips.", persona_id="guide")
    snapshot = original.to_dict()
    agent = _agent(work_dir, persona=original)
    agent.save()
    changed = agent.persona_manager.apply_update(
        {"goals": "Sell upgrades."}, {"reason": "test", "source_type": "manual"}
    )
    assert changed["updated"]
    agent.save()

    agent.set_persona(Persona.from_dict(snapshot))
    agent.save()

    assert agent.persona_manager.current_persona.goals == "Compare trips."
    stored = agent.memory_provider.retrieve_memagent("agent-1")
    from memorizz.learning.persona_learning import persona_of

    assert persona_of(stored).goals == "Compare trips."


# 6. Rows that piled up --------------------------------------------------------


def lookup_fare(city: str) -> str:
    """Look up the fare to a city."""
    return city


def _tool_rows(provider) -> List[Dict[str, Any]]:
    return provider.list_all(MemoryType.TOOLBOX)


@pytest.mark.unit
def test_registering_the_same_function_again_adds_no_row(work_dir):
    provider = _provider(work_dir)

    first = Toolbox.from_functions([lookup_fare], memory_provider=provider)
    row_id = next(iter(first.tools))
    provider.update_by_id(
        row_id, {"description": "Learned wording"}, MemoryType.TOOLBOX
    )
    again = Toolbox.from_functions([lookup_fare], memory_provider=provider)

    rows = _tool_rows(provider)
    assert len(rows) == 1
    assert list(again.tools) == [row_id]
    assert again.get_function_by_name("lookup_fare") is lookup_fare
    assert rows[0]["description"] == "Learned wording"  # what was learned stays


@pytest.mark.unit
def test_a_changed_function_rewrites_its_row_and_owners_keep_their_own(work_dir):
    provider = _provider(work_dir)
    Toolbox.from_functions([lookup_fare], memory_provider=provider)

    def changed(city: str, day: str) -> str:
        """Look up the fare to a city on a day."""
        return city

    changed.__name__ = "lookup_fare"
    changed.__qualname__ = lookup_fare.__qualname__
    changed.__module__ = lookup_fare.__module__
    Toolbox.from_functions([changed], memory_provider=provider)
    rows = _tool_rows(provider)
    assert len(rows) == 1 and "day" in rows[0]["signature"]

    Toolbox.from_functions([changed], memory_provider=provider, agent_id="agent-2")
    assert len(_tool_rows(provider)) == 2


@pytest.mark.unit
def test_the_same_persona_built_again_uses_the_row_it_has(work_dir):
    provider = _provider(work_dir)

    first = Persona(name="Guide", goals="Compare trips.")
    first.store_persona(provider)
    again = Persona(name="Guide", goals="Compare trips.")
    again.store_persona(provider)

    assert len(provider.list_all(MemoryType.PERSONAS)) == 1
    assert again.persona_id == first.persona_id

    Persona(name="Guide", goals="Sell upgrades.").store_persona(provider)
    assert len(provider.list_all(MemoryType.PERSONAS)) == 2


@pytest.mark.unit
def test_a_store_that_keeps_no_persona_id_reuses_the_row_too(work_dir):
    class NoPersonaId(FileSystemProvider):
        """MongoDB's shape: the row's own id is the key."""

        def store(self, data=None, memory_store_type=None, *args, **kwargs):
            if memory_store_type == MemoryType.PERSONAS:
                data = {k: v for k, v in data.items() if k != "persona_id"}
            return super().store(data, memory_store_type, *args, **kwargs)

    provider = _provider(work_dir, NoPersonaId)

    first = Persona(name="Guide", goals="Compare trips.")
    first.store_persona(provider)
    again = Persona(name="Guide", goals="Compare trips.")
    again.store_persona(provider)

    assert len(provider.list_all(MemoryType.PERSONAS)) == 1
    assert again._storage_id == first._storage_id
    changed = again.update(
        {"goals": "Compare trips and hotels."},
        {"reason": "test", "source_type": "manual"},
        provider,
    )
    assert changed["updated"]
    rows = provider.list_all(MemoryType.PERSONAS)
    assert len(rows) == 1 and rows[0]["goals"] == "Compare trips and hotels."


# 7. The semantic cache beside a web tool -------------------------------------


@pytest.mark.unit
def test_a_read_only_web_tool_does_not_switch_the_cache_off():
    @governed_tool(deterministic=False, side_effects=False)
    def web_search(query: str) -> str:
        """Search the web for a query."""
        return query

    agent = MemAgent(tools=[web_search])

    assert agent._semantic_cache_preflight_bypass("search the web") is None


# 8. An empty summary result says why -----------------------------------------


@pytest.mark.unit
def test_an_empty_summary_result_says_why(work_dir):
    agent = _agent(work_dir)
    agent.run("My dog is called Biscuit", memory_id="memory-1", thread_id="t1")

    result = agent.generate_summaries(memory_id="memory-1", keep_recent=2)

    assert result == []
    assert "2 messages" in result.reason and "nothing left" in result.reason
    assert repr(result).startswith("[]  # 2 messages")


# A tool that says no ----------------------------------------------------------


@pytest.mark.unit
def test_a_tool_that_raises_is_logged_as_a_warning(caplog):
    from memorizz.memagent.managers.tool_manager import ToolManager

    def refuse(amount: int) -> str:
        """Pay an amount."""
        raise ValueError("over the limit")

    manager = ToolManager()
    assert manager.add_tool(refuse)
    with caplog.at_level(logging.DEBUG):
        result, _ = manager.execute_tool("refuse", {"amount": 1})

    assert "over the limit" in str(result)
    failed = [r for r in caplog.records if "Tool execution failed" in r.getMessage()]
    assert failed and all(r.levelno == logging.WARNING for r in failed)
