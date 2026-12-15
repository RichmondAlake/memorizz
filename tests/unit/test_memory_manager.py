"""The memory manager: a small model that writes memory operations after a
turn and in consolidation. A stand-in function plays the model here; the
checks, the date resolver, where each operation lands, the fallback to the
background model, the log and the saved setting are what is tested."""

from __future__ import annotations

import json
import shutil
import tempfile
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from memorizz import memory_manager as mm
from memorizz.enums import MemoryType
from memorizz.learning.consolidation import (
    ADD_FACT,
    RETIRE_ATTRIBUTE,
    ConsolidationConfig,
)
from memorizz.long_term.semantic.entity_memory import EntityMemory
from memorizz.memagent import MemAgent
from memorizz.memagent.memory_routing import MemoryRoutingConfig
from memorizz.memory_provider import FileSystemConfig, FileSystemProvider

pytestmark = pytest.mark.unit

VECTOR = [1.0, 0.0, 0.0]
TODAY = date(2026, 4, 20)  # a Monday


@pytest.fixture()
def work_dir():
    path = Path(tempfile.mkdtemp(prefix="memorizz-manager-"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    for target in (
        "memorizz.embeddings.get_embedding",
        "memorizz.long_term.semantic.entity_memory.entity_memory.get_embedding",
        "memorizz.long_term.procedural.skillbox.skill.get_embedding",
    ):
        monkeypatch.setattr(target, lambda text: list(VECTOR))
    monkeypatch.setattr(
        "memorizz.long_term.semantic.knowledge_base._embed_chunks",
        lambda chunks: [list(VECTOR) for _ in chunks],
    )
    monkeypatch.setenv("MEMORIZZ_IMPORTANCE_RATER", "heuristic")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(mm, "today", lambda: TODAY)
    mm._MANAGERS.clear()


class _Embedder:
    def get_embedding(self, text: str) -> List[float]:
        return list(VECTOR)


def _provider(work_dir: Path) -> FileSystemProvider:
    return FileSystemProvider(
        FileSystemConfig(
            root_path=work_dir / "memory",
            embedding_provider=_Embedder(),
            use_faiss=False,
            lazy_vector_indexes=True,
        )
    )


class _Model:
    """The chat model ("ok"), and as background model an extractor that
    finds one fact in any message, so a fallback can be seen."""

    model = "stub"

    def __init__(self) -> None:
        self.prompts: List[str] = []

    def generate(self, messages, tools=None, **kwargs):
        return "ok"

    def generate_text(self, prompt: str, instructions: Optional[str] = None) -> str:
        self.prompts.append(prompt)
        if "I work at Initech" in prompt:
            return json.dumps(
                {
                    "facts": [
                        {
                            "entity": "user",
                            "entity_type": "person",
                            "attribute": "employer",
                            "value": "Initech",
                            "kind": "fact",
                            "evidence": "I work at Initech",
                        }
                    ],
                    "procedures": [],
                }
            )
        return '{"facts": [], "procedures": []}'

    def get_config(self) -> Dict[str, Any]:
        return {"provider": "openai", "model": "stub"}

    def get_context_window_tokens(self):
        return 32768

    def get_last_usage(self):
        return None


class _Manager:
    """A stand-in manager model: canned replies by a phrase in the prompt,
    NOOP otherwise. Records what it was shown."""

    def __init__(self, replies: Optional[Dict[str, Any]] = None) -> None:
        self.replies = dict(replies or {})
        self.calls: List[Dict[str, str]] = []

    def __call__(self, system: str, prompt: str) -> str:
        self.calls.append({"system": system, "prompt": prompt})
        # A turn is matched on what was said, not on the memories shown.
        said = prompt.split("<latest_turn>")[-1]
        for phrase, reply in self.replies.items():
            if phrase in said:
                if callable(reply):
                    reply = reply(prompt)
                return reply if isinstance(reply, str) else json.dumps(reply)
        return '{"operations": [{"op": "NOOP"}]}'


def _ops(*operations: Dict[str, Any]) -> Dict[str, Any]:
    return {"operations": list(operations)}


def _agent(work_dir: Path, manager: Any, **kwargs) -> MemAgent:
    kwargs.setdefault("model", _Model())
    kwargs.setdefault("memory_provider", _provider(work_dir))
    kwargs.setdefault("memory_ids", ["memory-1"])
    kwargs.setdefault("auto_register", False)
    kwargs.setdefault("agent_id", "agent-1")
    kwargs.setdefault("application_mode", "assistant")
    agent = MemAgent(memory_manager=manager, **kwargs)
    agent.with_entity_memory(True)
    return agent


def _say(agent: MemAgent, text: str, **kwargs) -> None:
    agent.run(text, memory_id="memory-1", thread_id="t1", user_id="leila", **kwargs)
    assert agent.wait_for_memory_upkeep(timeout=20)


def _facts(agent: MemAgent) -> Dict[str, Dict[str, Any]]:
    records = EntityMemory(agent.memory_provider).list_entities(
        memory_id="memory-1", user_id="leila"
    )
    return {
        attribute["name"]: attribute
        for record in records
        for attribute in record.get("attributes") or []
    }


def _calls(agent: MemAgent) -> List[Dict[str, Any]]:
    return mm.ManagerLog(agent.memory_provider).calls("agent-1")


# -- dates ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "phrase, expected",
    [
        ("last Saturday", "2026-04-18"),
        ("the day before yesterday", "2026-04-18"),
        ("yesterday", "2026-04-19"),
        ("a couple of weeks ago", "2026-04-06"),
        ("March 3rd", "2026-03-03"),
        ("on 3 March", "2026-03-03"),
        ("this morning", "2026-04-20"),
        ("three days ago", "2026-04-17"),
        ("recently", None),
        ("", None),
        (None, None),
    ],
)
def test_dates_come_from_the_users_words(phrase, expected):
    assert mm.resolve_when(phrase, "2026-04-20") == expected


def test_a_named_day_not_yet_reached_this_year_is_last_years():
    assert mm.resolve_when("on 25 December", "2026-04-20") == "2025-12-25"


# -- the checks ----------------------------------------------------------------

VIEW = [
    {"id": "m1", "type": "semantic", "content": "Lives in Leeds"},
    {"id": "m2", "type": "semantic", "content": "Has a dog named Rex"},
]


def test_an_unknown_id_is_skipped():
    checked = mm.check_operations(
        [{"op": "FORGET", "id": "m9", "reason": "asked"}], VIEW
    )
    assert [(c.status, c.reason) for c in checked] == [("skip", "unknown memory id m9")]


def test_one_change_per_memory_the_first_wins():
    checked = mm.check_operations(
        [
            {
                "op": "REFINE",
                "id": "m1",
                "type": "semantic",
                "content": "Lives in York",
            },
            {"op": "FORGET", "id": "m1", "reason": "asked"},
            {"op": "FORGET", "id": "m2", "reason": "asked"},
        ],
        VIEW,
    )
    assert [c.status for c in checked] == ["apply", "skip", "apply"]
    assert "already changed" in checked[1].reason


def test_a_missing_field_or_unknown_type_is_skipped():
    checked = mm.check_operations(
        [
            {"op": "RETAIN", "type": "semantic"},
            {"op": "RETAIN", "type": "fact", "content": "Likes tea"},
            {"op": "REMEMBER", "content": "Likes tea"},
            "RETAIN",
            {"op": "NOOP"},
        ],
        VIEW,
    )
    assert [c.status for c in checked] == ["skip", "skip", "skip", "skip", "noop"]
    assert "unknown operation" in checked[2].reason


def test_merges_need_two_different_memories():
    checked = mm.check_operations(
        [
            {"op": "MERGE", "ids": ["m1"], "type": "semantic", "content": "x"},
            {"op": "MERGE", "ids": ["m1", "m1"], "type": "semantic", "content": "x"},
            {"op": "MERGE", "ids": ["m1", "m2"], "type": "semantic", "content": "x"},
            {"op": "RESOLVE", "ids": ["m2", "m1"], "type": "semantic", "content": "y"},
        ],
        VIEW,
        mm.CONSOLIDATE,
    )
    assert [c.status for c in checked] == ["skip", "skip", "apply", "skip"]
    assert "two or more different" in checked[0].reason
    assert "already changed" in checked[3].reason


def test_an_operation_of_the_other_task_is_skipped():
    turn = mm.check_operations(
        [{"op": "MERGE", "ids": ["m1", "m2"], "type": "semantic", "content": "x"}], VIEW
    )
    assert turn[0].status == "skip" and "not a turn operation" in turn[0].reason


def test_a_fact_already_in_memory_or_not_in_the_message_is_skipped():
    checked = mm.check_operations(
        [
            {"op": "RETAIN", "type": "semantic", "content": "lives in Leeds"},
            {"op": "RETAIN", "type": "semantic", "content": "Owns a yacht"},
            {"op": "RETAIN", "type": "semantic", "content": "Plays the cello"},
        ],
        VIEW,
        message="I play cello on weekends",
    )
    assert [c.reason for c in checked] == [
        "already in memory",
        "not in what the user wrote",
        "",
    ]


def test_time_words_the_user_did_not_write_leave_the_event_undated():
    ops = [
        {"op": "RETAIN", "type": "episodic", "content": "Signed up for a marathon",
         "when": "yesterday"},
        {"op": "RETAIN", "type": "episodic", "content": "Ran a 10k race",
         "when": "on 3 March"},
    ]  # fmt: skip
    checked = mm.check_operations(
        ops, [], message="I signed up for a marathon, and ran a 10k on the 3rd of March"
    )
    assert [c.status for c in checked] == ["apply", "apply"]
    assert checked[0].op["when"] is None
    assert "'yesterday' are not in the message" in checked[0].reason
    assert checked[1].op["when"] == "on 3 March" and not checked[1].reason
    # What the model wrote is left as it was.
    assert ops[0]["when"] == "yesterday"
    assert mm.when_was_said("last Saturday", "Did it last saturday!")
    assert not mm.when_was_said("on 3 March", "I ran it on 30 March")


def test_the_reply_is_shown_only_to_a_model_trained_on_replies():
    seen = []

    def model(system, prompt):
        seen.append(prompt)
        return '{"operations": [{"op": "NOOP"}]}'

    mm.MemoryManager(model).turn(
        "I ran a 10k", "You live in Bristol", today="2026-04-20"
    )
    trained_on_replies = mm.ManagerManifest(reads_reply=True)
    mm.MemoryManager(model, manifest=trained_on_replies).turn(
        "I ran a 10k", "You live in Bristol", today="2026-04-20"
    )
    assert "Bristol" not in seen[0] and "assistant: Good to know.\n" in seen[0]
    assert "assistant: You live in Bristol" in seen[1]
    # Training and scoring build the prompt the same way, so a reply that
    # gives the operation away is never what the model learns from.
    example = {"task": "turn", "today": "2026-04-20", "memories": [],
               "user": "Actually it is Leeds", "assistant": "Sorry about that, fixed."}  # fmt: skip
    assert "Sorry about that" not in mm.messages_for(example)[1]["content"]
    assert "assistant: Good to know." in mm.messages_for(example)[1]["content"]
    assert (
        "Sorry about that" in mm.messages_for(example, trained_on_replies)[1]["content"]
    )
    assert mm.ManagerManifest.from_dict(trained_on_replies.to_dict()).reads_reply
    own = mm.ManagerManifest(neutral_reply="Okay.")
    assert "assistant: Okay." in mm.messages_for(example, own)[1]["content"]


def test_a_reply_that_is_not_json_has_no_operations():
    assert mm.parse_ops("I think we should store it") == (None, False)
    assert mm.parse_ops('{"ops": []}') == (None, False)
    ops, ok = mm.parse_ops('Sure: {"operations": [{"op": "NOOP"}]} done')
    assert ops == [{"op": "NOOP"}] and ok


def test_scoring_matches_operations_content_and_dates():
    gold = [
        {
            "op": "RETAIN",
            "type": "episodic",
            "content": "Ran a 10k race",
            "when": "yesterday",
        }
    ]
    right = mm.score(
        '{"operations": [{"op": "RETAIN", "type": "episodic", '
        '"content": "Ran a 10k", "when": "yesterday"}]}',
        gold,
        "2026-04-20",
    )
    assert right["ops_exact"] and right["date_exact"] == [True]
    assert 0.8 < right["content_f1"][0] < 1
    wrong = mm.score('{"operations": [{"op": "NOOP"}]}', gold, "2026-04-20")
    assert not wrong["ops_exact"] and wrong["date_exact"] == [False]
    both = mm.report(
        [
            {
                "task": "turn",
                "scenario": "retain_event",
                "today": "2026-04-20",
                "operations": gold,
            },
            {
                "task": "turn",
                "scenario": "retain_event",
                "today": "2026-04-20",
                "operations": gold,
            },
        ],
        [
            '{"operations": [{"op": "RETAIN", "type": "episodic", '
            '"content": "Ran a 10k race", "when": "yesterday"}]}',
            "nonsense",
        ],
    )
    assert both["ops_exact"] == 0.5 and both["json_valid"] == 0.5
    assert both["by_scenario"]["retain_event"] == {"n": 2, "ops_exact": 0.5}
    assert both["per_example"] == [1, 0]


def test_the_prompt_is_the_layout_the_model_was_trained_on():
    prompt = mm.turn_prompt("2026-04-20", VIEW[:1], "hi", "hello")
    assert prompt == (
        "<today>2026-04-20 (Monday)</today>\n"
        '<existing_memories>\n[{"id": "m1", "type": "semantic", '
        '"content": "Lives in Leeds"}]\n</existing_memories>\n'
        "<latest_turn>\nuser: hi\nassistant: hello\n</latest_turn>"
    )


# -- which manager -------------------------------------------------------------


def test_a_manager_is_named_like_a_decision_model(work_dir):
    assert mm.MemoryManagerConfig.from_value(None) is None
    assert mm.MemoryManagerConfig.from_value("off") is None
    run = mm.MemoryManagerConfig.from_value("finetuned:run_abc")
    assert (run.backend, run.model, run.spec) == (
        "finetuned",
        "run_abc",
        "finetuned:run_abc",
    )
    assert mm.MemoryManagerConfig.from_value(True).model == mm.ACTIVE
    folder = mm.MemoryManagerConfig.from_value(str(work_dir))
    assert (folder.backend, folder.model) == ("local", str(work_dir))
    assert mm.MemoryManagerConfig.from_value(folder.to_dict()) == folder
    function = mm.MemoryManagerConfig.from_value(_Manager())
    assert function.backend == "custom" and function.to_dict() == {
        "backend": "custom",
        "model": "_Manager",
    }
    with pytest.raises(ValueError):
        mm.MemoryManagerConfig.from_value("gpt-something")


def test_a_folder_without_weights_says_so(work_dir):
    (work_dir / "config.json").write_text("{}")
    manager = mm.MemoryManager.load(work_dir)
    assert "no weights" in manager.problem
    assert mm.folder_problem(work_dir / "missing").startswith("No model folder")


def test_the_manifest_ships_with_the_model(work_dir):
    manifest = mm.ManagerManifest(version="3", base_model="LiquidAI/LFM3-1.7B")
    manifest.save(work_dir)
    loaded = mm.ManagerManifest.load(work_dir)
    assert loaded.version == "3" and loaded.turn_system == mm.TURN_SYSTEM
    assert loaded.generation["max_new_tokens"] == 320
    (work_dir / mm.MANIFEST_FILE).write_text(json.dumps({"schema": "other-v9"}))
    with pytest.raises(ValueError, match="other-v9"):
        mm.ManagerManifest.load(work_dir)


def test_feature_switches():
    assert mm.manager_setting(None) is None
    assert mm.manager_setting(False) is False
    assert mm.manager_setting("on") is True
    assert mm.manager_setting("finetuned:r1") == "finetuned:r1"
    agents = mm.MemoryManagerConfig.from_value("finetuned:r1")
    assert mm.resolve(None, agents) is agents
    assert mm.resolve(False, agents) is None
    assert mm.resolve(True, None).model == mm.ACTIVE
    assert mm.resolve("finetuned:r2", agents).model == "r2"
    routing = MemoryRoutingConfig.from_value({"manager": "finetuned:r1"})
    assert not routing.enabled and routing.worth_saving
    assert routing.to_dict()["manager"] == "finetuned:r1"
    assert MemoryRoutingConfig.from_value(routing.to_dict()).manager == "finetuned:r1"
    consolidation = ConsolidationConfig.from_value({"manager": False})
    assert consolidation.to_dict()["manager"] is False


# -- the brief's acceptance tests, on an agent ---------------------------------


def test_two_facts_in_one_message_are_two_memories(work_dir):
    manager = _Manager(
        {
            "I'm Leila": _ops(
                {"op": "RETAIN", "type": "semantic", "content": "Name is Leila"},
                {"op": "RETAIN", "type": "semantic", "content": "Lives in Bristol"},
            )
        }
    )
    agent = _agent(work_dir, manager)
    _say(agent, "I'm Leila and I live in Bristol")
    facts = _facts(agent)
    assert {name: a["value"] for name, a in facts.items()} == {
        "name_is_leila": "Name is Leila",
        "lives_in_bristol": "Lives in Bristol",
    }
    assert all(a["kind"] == "fact" and a["level"] == 2 for a in facts.values())
    # The model read today's date with its weekday, and the turn.
    assert "<today>2026-04-20 (Monday)</today>" in manager.calls[0]["prompt"]
    assert "user: I'm Leila and I live in Bristol" in manager.calls[0]["prompt"]
    # ... but not the assistant's reply: a real reply restates what the
    # assistant remembers, and the model would store it again.
    assert manager.calls[0]["prompt"].endswith(
        "assistant: Good to know.\n</latest_turn>"
    )
    # The background model was not asked to extract anything.
    assert not agent.model.prompts
    agent.close()


def test_an_event_is_dated_in_code_from_the_users_words(work_dir):
    manager = _Manager(
        {
            "half marathon": _ops(
                {
                    "op": "RETAIN",
                    "type": "episodic",
                    "content": "Ran their first half marathon",
                    "when": "last Saturday",
                }
            ),
            "moved house": _ops(
                {
                    "op": "RETAIN",
                    "type": "episodic",
                    "content": "Moved house",
                    "when": "recently",
                }
            ),
        }
    )
    agent = _agent(work_dir, manager)
    _say(agent, "I did my first half marathon last Saturday")
    _say(agent, "I moved house recently")
    facts = _facts(agent)
    run = facts["ran_their_first_half_marathon"]
    assert run["kind"] == "event"
    assert run["valid_from"] == "2026-04-18" and run["when_said"] == "last Saturday"
    # A phrase that names no day: no date, and the user's words are kept.
    move = facts["moved_house"]
    assert "valid_from" not in move and move["when_said"] == "recently"
    # The date reaches the prompt beside the event.
    profile = agent.entity_memory_manager._simplify_record(
        EntityMemory(agent.memory_provider).list_entities(
            memory_id="memory-1", user_id="leila"
        )[0]
    )
    assert profile["attributes"]["ran_their_first_half_marathon"] == (
        "Ran their first half marathon (on 2026-04-18)"
    )
    assert profile["attributes"]["moved_house"] == "Moved house (recently)"
    agent.close()


def test_a_fact_about_someone_else_writes_nothing(work_dir):
    agent = _agent(work_dir, _Manager())
    _say(agent, "My brother just moved to Leeds")
    assert _facts(agent) == {}
    call = _calls(agent)[0]
    assert call["operations"] == [{"op": {"op": "NOOP"}, "status": "noop"}]
    assert call["user"] == "My brother just moved to Leeds"
    agent.close()


def test_a_passing_state_is_not_stored_with_the_event(work_dir):
    manager = _Manager(
        {
            "Ran a 10k": _ops(
                {
                    "op": "RETAIN",
                    "type": "episodic",
                    "content": "Ran a 10k",
                    "when": "yesterday",
                }
            )
        }
    )
    agent = _agent(work_dir, manager)
    _say(agent, "Ran a 10k yesterday, legs are wrecked")
    facts = _facts(agent)
    assert list(facts) == ["ran_a_10k"]
    assert facts["ran_a_10k"]["valid_from"] == "2026-04-19"
    agent.close()


def test_the_users_verb_is_kept(work_dir):
    manager = _Manager(
        {
            "signed up": _ops(
                {
                    "op": "RETAIN",
                    "type": "episodic",
                    "content": "Signed up for a marathon",
                    "when": None,
                }
            )
        }
    )
    agent = _agent(work_dir, manager)
    _say(agent, "I signed up for a marathon")
    assert _facts(agent)["signed_up_for_a_marathon"]["value"] == (
        "Signed up for a marathon"
    )
    agent.close()


def test_invalid_json_falls_back_to_the_background_model(work_dir):
    manager = _Manager({"Initech": "Sure! I will remember that."})
    background = _Model()
    agent = _agent(work_dir, manager, background_model=background)
    _say(agent, "I work at Initech")
    # The background model extracted the fact the usual way.
    assert _facts(agent)["employer"]["value"] == "Initech"
    assert any("I work at Initech" in prompt for prompt in background.prompts)
    call = _calls(agent)[0]
    assert call["fallback"] is True and call["valid"] is False
    assert call["raw"] == "Sure! I will remember that."
    agent.close()


def test_a_manager_that_raises_falls_back_too(work_dir):
    def broken(system: str, prompt: str) -> str:
        raise RuntimeError("out of memory")

    background = _Model()
    agent = _agent(work_dir, broken, background_model=background)
    _say(agent, "I work at Initech")
    assert _facts(agent)["employer"]["value"] == "Initech"
    assert "RuntimeError" in _calls(agent)[0]["error"]
    agent.close()


def test_an_unknown_id_or_a_memory_named_twice_is_skipped_and_logged(work_dir):
    manager = _Manager(
        {
            "I'm Leila": _ops(
                {"op": "RETAIN", "type": "semantic", "content": "Lives in Bristol"}
            ),
            "moved to Leeds": _ops(
                {"op": "FORGET", "id": "m7", "reason": "asked"},
                {
                    "op": "REFINE",
                    "id": "m1",
                    "type": "semantic",
                    "content": "Lives in Leeds (previously Bristol)",
                },
                {"op": "FORGET", "id": "m1", "reason": "asked"},
            ),
        }
    )
    agent = _agent(work_dir, manager)
    _say(agent, "I'm Leila and I live in Bristol")
    _say(agent, "I have moved to Leeds")
    # The first change to m1 won; nothing was forgotten.
    fact = _facts(agent)["lives_in_bristol"]
    assert fact["value"] == "Lives in Leeds (previously Bristol)"
    assert fact["history"][0]["value"] == "Lives in Bristol"
    logged = _calls(agent)[0]["operations"]
    assert [item["status"] for item in logged] == ["skip", "applied", "skip"]
    assert logged[0]["reason"] == "unknown memory id m7"
    assert "already changed" in logged[2]["reason"]
    # The model was shown the stored memory under a short id.
    assert '"id": "m1"' in manager.calls[1]["prompt"]
    assert '"content": "Lives in Bristol"' in manager.calls[1]["prompt"]
    agent.close()


def test_a_correction_is_not_a_change(work_dir):
    manager = _Manager(
        {
            "live in Bristol": _ops(
                {"op": "RETAIN", "type": "semantic", "content": "Lives in Bristol"}
            ),
            "Brighton, not Bristol": _ops(
                {
                    "op": "REFINE",
                    "id": "m1",
                    "type": "semantic",
                    "content": "Lives in Brighton",
                }
            ),
        }
    )
    agent = _agent(work_dir, manager)
    _say(agent, "I live in Bristol")
    _say(agent, "Sorry, I meant Brighton, not Bristol")
    fact = _facts(agent)["lives_in_bristol"]
    assert fact["value"] == "Lives in Brighton"
    assert fact["history"][0]["corrected"] is True
    agent.close()


def test_forget_retires_the_fact_and_keeps_it(work_dir):
    manager = _Manager(
        {
            "dog named Rex": _ops(
                {"op": "RETAIN", "type": "semantic", "content": "Has a dog named Rex"}
            ),
            "forget": _ops(
                {"op": "FORGET", "id": "m1", "reason": "user asked to forget"}
            ),
        }
    )
    agent = _agent(work_dir, manager)
    _say(agent, "I have a dog named Rex")
    _say(agent, "Please forget that I have a dog")
    assert _facts(agent) == {}
    record = EntityMemory(agent.memory_provider).list_entities(
        memory_id="memory-1", user_id="leila"
    )[0]
    retired = record["metadata"]["retired_attributes"]
    assert retired[0]["value"] == "Has a dog named Rex"
    assert retired[0]["retired_by"].startswith("memory_manager:mc_")
    assert retired[0]["retired_reason"] == "user asked to forget"
    agent.close()


def test_a_question_is_queued_and_writes_nothing_until_answered(work_dir):
    manager = _Manager(
        {
            "live in Leeds": _ops(
                {"op": "RETAIN", "type": "semantic", "content": "Lives in Leeds"}
            ),
            "Glasgow": _ops(
                {
                    "op": "ASK_USER",
                    "id": "m1",
                    "question": "Do you live in Glasgow now?",
                }
            ),
        }
    )
    agent = _agent(work_dir, manager)
    _say(agent, "I live in Leeds")
    _say(agent, "The weather here in Glasgow is awful")
    assert _facts(agent)["lives_in_leeds"]["value"] == "Lives in Leeds"
    (question,) = agent.memory_questions()
    assert question["question"] == "Do you live in Glasgow now?"
    assert question["memory"]["content"] == "Lives in Leeds"
    agent.answer_memory_question(
        question["question_id"], "Lives in Glasgow (previously Leeds)"
    )
    assert _facts(agent)["lives_in_leeds"]["value"] == (
        "Lives in Glasgow (previously Leeds)"
    )
    assert agent.memory_questions() == []
    with pytest.raises(ValueError):
        agent.answer_memory_question(question["question_id"])
    agent.close()


def test_a_question_can_be_dismissed(work_dir):
    manager = _Manager(
        {
            "live in Leeds": _ops(
                {"op": "RETAIN", "type": "semantic", "content": "Lives in Leeds"}
            ),
            "Glasgow": _ops(
                {"op": "ASK_USER", "id": "m1", "question": "Did you move?"}
            ),
        }
    )
    agent = _agent(work_dir, manager)
    _say(agent, "I live in Leeds")
    _say(agent, "Glasgow is rainy")
    (question,) = agent.memory_questions()
    closed = agent.answer_memory_question(question["question_id"])
    assert closed["status"] == "dismissed"
    assert _facts(agent)["lives_in_leeds"]["value"] == "Lives in Leeds"
    agent.close()


def test_a_procedure_goes_to_the_procedures_namespace(work_dir):
    manager = _Manager(
        {
            "metric": _ops(
                {
                    "op": "RETAIN",
                    "type": "procedural",
                    "content": "Wants answers in metric units",
                }
            )
        }
    )
    agent = _agent(work_dir, manager)
    _say(agent, "From now on, always answer in metric units")
    notes = [
        row
        for row in agent.memory_provider.list_all(MemoryType.KNOWLEDGE_BASE)
        if row.get("namespace") == "procedures"
    ]
    assert len(notes) == 1
    assert "Wants answers in metric units" in json.dumps(notes[0])
    assert _facts(agent) == {}
    agent.close()


def test_nothing_is_kept_from_a_sealed_conversation(work_dir):
    manager = _Manager(
        {
            "Bristol": _ops(
                {"op": "RETAIN", "type": "semantic", "content": "Lives in Bristol"}
            )
        }
    )
    agent = _agent(work_dir, manager)
    item = {
        "text": "I live in Bristol",
        "memory_id": "memory-1",
        "entity_memory_id": "memory-1",
        "user_id": "leila",
        "sealed": True,
    }
    receipt = agent._manage_turn(item)
    assert receipt["stored"] is False and not manager.calls
    agent.close()


def test_the_turn_path_can_stay_on_the_background_model(work_dir):
    manager = _Manager()
    background = _Model()
    agent = _agent(
        work_dir,
        manager,
        background_model=background,
        memory_routing={"manager": False},
    )
    _say(agent, "I work at Initech")
    assert not manager.calls
    assert _facts(agent)["employer"]["value"] == "Initech"
    agent.close()


def test_the_setting_is_saved_and_restored(work_dir):
    provider = _provider(work_dir)
    agent = _agent(
        work_dir, "finetuned:run_abc", memory_provider=provider, auto_register=True
    )
    agent.save()
    assert agent.manager_model.spec == "finetuned:run_abc"
    restored = MemAgent.load(agent.agent_id, memory_provider=provider, model=_Model())
    assert restored.manager_model == agent.manager_model
    # The agent's own conversation-memory manager is still what it was.
    assert hasattr(restored.memory_manager, "clear_conversation_cache")
    restored.with_memory_manager(None)
    assert restored.manager_model is None
    agent.close()
    restored.close()


def test_a_missing_model_falls_back_without_failing_the_turn(work_dir):
    background = _Model()
    agent = _agent(
        work_dir, str(work_dir / "no-such-model"), background_model=background
    )
    _say(agent, "I work at Initech")
    assert _facts(agent)["employer"]["value"] == "Initech"
    assert "No model folder" in agent._manager_problems["turns"]
    agent.close()


# -- consolidation -------------------------------------------------------------


def _seed(agent: MemAgent, *facts: str) -> None:
    replies = {
        fact: _ops({"op": "RETAIN", "type": "semantic", "content": fact})
        for fact in facts
    }
    agent.manager_model.function.replies.update(replies)
    for fact in facts:
        _say(agent, fact)


def test_a_plan_from_the_managers_operations_is_applied_and_restored(work_dir):
    manager = _Manager()
    agent = _agent(work_dir, manager)
    _seed(
        agent,
        "Works as a nurse",
        "Has a job as a nurse",
        "Lives in Bristol",
        "Lives in Leeds",
        "Has a dog named Rex",
    )
    before = {name: a["value"] for name, a in _facts(agent).items()}
    assert len(before) == 5

    def consolidate(prompt: str) -> Dict[str, Any]:
        view = json.loads(prompt.split("<memories>\n")[1].split("\n</memories>")[0])
        ids = {row["content"]: row["id"] for row in view}
        assert all(row["recorded"] == "2026-04-20" or row["recorded"] for row in view)
        return _ops(
            {
                "op": "MERGE",
                "ids": [ids["Works as a nurse"], ids["Has a job as a nurse"]],
                "type": "semantic",
                "content": "Works as a nurse",
            },
            {
                "op": "RESOLVE",
                "ids": [ids["Lives in Bristol"], ids["Lives in Leeds"]],
                "type": "semantic",
                "content": "Lives in Leeds (previously Bristol)",
            },
            {
                "op": "MERGE",
                "ids": [ids["Has a dog named Rex"], "m99"],
                "type": "semantic",
                "content": "Has a dog",
            },
        )

    manager.replies = {"<memories>": consolidate}
    plan = agent.plan_memory_consolidation("memory-1", user_id="leila")
    assert plan.model.startswith("memory manager custom · _Manager")
    kinds = [(op.kind, op.details["attribute"]) for op in plan.ops]
    assert kinds == [
        # The merged wording is one fact as it stands: it stays.
        (RETIRE_ATTRIBUTE, "has_a_job_as_a_nurse"),
        # The resolved wording is new: it is added and both sources retired.
        (ADD_FACT, "lives_in_leeds_2"),
        (RETIRE_ATTRIBUTE, "lives_in_bristol"),
        (RETIRE_ATTRIBUTE, "lives_in_leeds"),
    ]
    assert any("unknown memory id m99" in warning for warning in plan.warnings)
    # A dry run: nothing changed yet.
    assert {n: a["value"] for n, a in _facts(agent).items()} == before

    result = agent.apply_memory_consolidation(plan.plan_id, approved_by="leila")
    assert not result.errors
    after = {name: a["value"] for name, a in _facts(agent).items()}
    assert after == {
        "works_as_a_nurse": "Works as a nurse",
        "has_a_dog_named_rex": "Has a dog named Rex",
        "lives_in_leeds_2": "Lives in Leeds (previously Bristol)",
    }

    agent.restore_memory_consolidation(
        plan.plan_id, approved_by="leila", memory_id="memory-1", user_id="leila"
    )
    assert {n: a["value"] for n, a in _facts(agent).items()} == before
    agent.close()


def test_a_summary_of_old_events_is_an_event_from_the_first_date(work_dir):
    manager = _Manager()
    agent = _agent(work_dir, manager)
    manager.replies = {
        text: _ops(
            {"op": "RETAIN", "type": "episodic", "content": content, "when": when}
        )
        for text, content, when in [
            ("first", "Ran a 5k", "on 3 January"),
            ("second", "Ran a 10k", "on 10 January"),
            ("third", "Ran a half marathon", "on 17 January"),
        ]
    }
    for text, day in (("first", 3), ("second", 10), ("third", 17)):
        _say(agent, f"My {text} race: ran it on {day} January")
    assert len(_facts(agent)) == 3
    manager.replies = {
        "<memories>": _ops(
            {
                "op": "SUMMARISE",
                "ids": ["m1", "m2", "m3"],
                "content": "Ran three races (2026-01 to 2026-01)",
            }
        )
    }
    plan = agent.plan_memory_consolidation("memory-1", user_id="leila")
    agent.apply_memory_consolidation(plan.plan_id, approved_by="leila")
    (fact,) = _facts(agent).values()
    assert fact["value"] == "Ran three races (2026-01 to 2026-01)"
    assert fact["kind"] == "event" and fact["valid_from"] == "2026-01-03"
    agent.close()


def test_consolidation_falls_back_when_the_reply_cannot_be_used(work_dir):
    manager = _Manager()
    background = _Model()
    agent = _agent(work_dir, manager, background_model=background)
    _seed(agent, "Works as a nurse", "Has a job as a nurse")
    manager.replies = {"<memories>": "no json here"}
    plan = agent.plan_memory_consolidation("memory-1", user_id="leila")
    assert plan.ops == ()
    assert any("could not be used" in warning for warning in plan.warnings)
    # The background model reviewed the record instead.
    assert any("nurse" in prompt for prompt in background.prompts)
    agent.close()


def test_consolidation_can_stay_on_the_background_model(work_dir):
    manager = _Manager()
    agent = _agent(
        work_dir, manager, memory_consolidation={"manager": False, "enabled": False}
    )
    _seed(agent, "Works as a nurse", "Has a job as a nurse")
    calls = len(manager.calls)
    agent.plan_memory_consolidation("memory-1", user_id="leila")
    assert len(manager.calls) == calls
    agent.close()


# -- the learning-loop log -----------------------------------------------------


def test_a_corrected_call_becomes_a_training_example(work_dir):
    manager = _Manager(
        {
            "marathon": _ops(
                {
                    "op": "RETAIN",
                    "type": "episodic",
                    "content": "Ran a marathon",
                    "when": None,
                }
            )
        }
    )
    agent = _agent(work_dir, manager)
    _say(agent, "I signed up for a marathon")
    log = mm.ManagerLog(agent.memory_provider)
    (call,) = log.calls("agent-1")
    assert call["memories"] == [] and call["today"] == "2026-04-20"
    assert log.as_example(call) is None
    gold = [
        {
            "op": "RETAIN",
            "type": "episodic",
            "content": "Signed up for a marathon",
            "when": None,
        }
    ]
    log.correct(call["call_id"], gold, by="leila", note="signing up is not running")
    example = log.as_example(log.call(call["call_id"]))
    assert example["label"] == {"operations": gold}
    assert example["input"]["user"] == "I signed up for a marathon"
    with pytest.raises(ValueError):
        log.correct(call["call_id"], [{"op": "RETAIN"}])
    agent.close()


def _gate_answers(questions: Dict[str, Any], durable: float) -> Dict[str, Any]:
    out = {}
    for name, question in questions.items():
        if question["type"] == "noul":
            out[name] = {"type": "noul", "noul": durable}
        else:
            out[name] = {"type": "choice", "probabilities": {"fact": 1.0}}
    return out


def test_the_gate_does_not_hide_a_forget_request_from_the_manager(work_dir):
    """The gate asks whether a message holds something worth keeping. A
    request to forget does not, and it is the manager's to act on."""

    def gate(state, questions):
        return _gate_answers(
            questions, 0.9 if "dog" in state and "have" in state else 0.1
        )

    manager = _Manager(
        {
            "I have a dog": _ops(
                {"op": "RETAIN", "type": "semantic", "content": "Has a dog named Rex"}
            ),
            "forget": lambda prompt: _ops(
                {"op": "FORGET", "id": "m1", "reason": "the user asked"}
            ),
        }
    )
    agent = _agent(work_dir, manager, memory_routing={"extraction_gate": gate})
    # Nothing stored yet: there is nothing to change, so the gate's verdict stands.
    _say(agent, "lol ok so anyway")
    assert manager.calls == [] and agent._last_capture_gate["skipped"] is True
    _say(agent, "I have a dog named Rex")
    assert list(_facts(agent)) == ["has_a_dog_named_rex"]
    # The gate judges this one not worth keeping too, and the manager reads it.
    _say(agent, "Please forget what I said about my pet")
    assert agent._last_capture_gate == {
        **agent._last_capture_gate,
        "skipped": False,
        "read_by_manager": True,
    }
    assert len(manager.calls) == 2
    assert _facts(agent) == {}
    # With that gone there is nothing left to change: the gate stands again.
    _say(agent, "The weather is awful today")
    assert len(manager.calls) == 2
    # No usable reply to a message the gate judged empty: nobody extracts it.
    _say(agent, "I have a dog named Rex")
    manager.replies = {"weather": "not json"}
    _say(agent, "The weather is awful today")
    assert len(manager.calls) == 4 and not agent.model.prompts
    agent.close()


def test_a_refined_value_has_to_come_from_the_message():
    view = [{"id": "m1", "type": "semantic", "content": "Adopted a dog named Biscuit"}]
    wrong = {
        "op": "REFINE",
        "id": "m1",
        "type": "semantic",
        "content": "Has a dog named Biscuit (previously adopted a dog named Biscuit)",
    }
    (checked,) = mm.check_operations(
        [wrong], view, message="Actually I've moved to Leeds"
    )
    assert checked.status == "skip" and checked.reason == "not in what the user wrote"
    # The "(previously ...)" tail is the old value, so it does not count.
    moved = {
        "op": "REFINE",
        "id": "m1",
        "type": "semantic",
        "content": "Lives in Leeds (previously Bristol)",
    }
    (checked,) = mm.check_operations(
        [moved], view, message="Actually I've moved to Leeds"
    )
    assert checked.status == "apply"
    # A change to the value it already has is no change.
    same = {
        "op": "REFINE",
        "id": "m1",
        "type": "semantic",
        "content": "Adopted a dog named Biscuit (previously adopted a dog named Biscuit)",
    }
    (checked,) = mm.check_operations(
        [same], view, message="Please forget that I adopted a dog named Biscuit"
    )
    assert checked.status == "skip" and checked.reason == "the value did not change"


def test_with_a_manager_the_chat_model_has_no_memory_write_tool(work_dir):
    """One writer. With its own tools the chat model files the user's facts
    under their name, where the manager cannot change or forget them."""
    manager = _Manager()
    agent = _agent(work_dir, manager, memory_routing=True)
    tools = set(agent.tool_manager.list_tools())
    assert "entity_memory_lookup" in tools  # reading stays
    assert not {"entity_memory_upsert", "remember"} & tools
    prompt = agent._build_system_prompt()
    assert "You have no tool for this and need none" in prompt
    assert "entity_memory_upsert" not in prompt

    # Without a manager the tools are the chat model's again.
    agent.with_memory_manager(None)
    assert {"entity_memory_upsert", "remember"} <= set(agent.tool_manager.list_tools())
    assert "entity_memory_upsert" in agent._build_system_prompt()
    agent.with_memory_manager(manager)
    assert not {"entity_memory_upsert", "remember"} & set(
        agent.tool_manager.list_tools()
    )

    # A manager kept off the turns (consolidation only) leaves them too.
    agent.with_memory_routing({"enabled": True, "manager": False})
    assert {"entity_memory_upsert", "remember"} <= set(agent.tool_manager.list_tools())
    agent.close()


def test_a_loaded_agent_with_a_manager_has_no_memory_write_tool(work_dir):
    provider = _provider(work_dir)
    folder = work_dir / "manager-model"
    folder.mkdir()
    agent = _agent(
        work_dir,
        str(folder),
        memory_provider=provider,
        memory_routing=True,
        auto_register=True,
    )
    agent.save()
    agent.close()
    loaded = MemAgent.load("agent-1", memory_provider=provider, model=_Model())
    assert loaded.manager_model is not None
    tools = set(loaded.tool_manager.list_tools())
    assert "entity_memory_upsert" not in tools and "remember" not in tools
    loaded.close()
