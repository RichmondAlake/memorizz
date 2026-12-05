"""The fixes for the MemoRizz bugs found testing the workshop notebook
(2026-12-05): one section per finding, in the finding's order."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest

from memorizz._time import local_now, now_for_prompt, spoken_date
from memorizz.memagent import MemAgent
from memorizz.memory_provider import FileSystemConfig, FileSystemProvider
from memorizz.tooling import argument_refusal, checks_arguments

LLM = {"provider": "ollama", "model": "qwen2.5:7b"}


@pytest.fixture()
def provider(tmp_path):
    store = FileSystemProvider(
        FileSystemConfig(root_path=Path(tmp_path) / "memory", lazy_vector_indexes=True)
    )
    yield store
    store.close()


# ---------------------------------------------------------------------------
# 1. The agent knows today's date
# ---------------------------------------------------------------------------


def test_the_prompt_date_names_the_day_the_time_and_the_zone():
    moment = datetime(2026, 12, 5, 14, 32, tzinfo=ZoneInfo("Europe/London"))

    assert now_for_prompt(now=moment) == (
        "Saturday 5 December 2026, 14:32 (Europe/London, UTC+00:00)"
    )
    assert spoken_date(moment) == "Saturday 5 December 2026"


def test_a_zone_that_is_not_one_falls_back_to_the_machine(monkeypatch):
    monkeypatch.delenv("MEMORIZZ_DEFAULT_TIMEZONE", raising=False)

    assert local_now("Not/AZone").tzinfo is not None
    assert local_now("Asia/Tokyo").utcoffset().total_seconds() == 9 * 3600


def test_every_turn_carries_the_date_in_the_owners_time_zone(memagent_with_mocks):
    agent = memagent_with_mocks
    agent.default_timezone = "Asia/Tokyo"

    block = agent._build_volatile_context_block({}, None)

    assert "Current date and time: " in block
    assert "(Asia/Tokyo, UTC+09:00)" in block
    # A request's own time zone wins over the agent's.
    block = agent._build_volatile_context_block({}, {"timezone": "America/New_York"})
    assert "America/New_York" in block


def test_a_cached_answer_is_only_reused_on_the_day_it_was_given(memagent_with_mocks):
    agent = memagent_with_mocks
    agent.default_timezone = "UTC"

    metadata = agent._semantic_cache_metadata(None)

    today = datetime.now(timezone.utc).date().isoformat()
    assert today in json.dumps(metadata)


def test_extracted_facts_are_asked_for_with_todays_date():
    from memorizz.memagent.memory_routing import extract_memories

    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return "{}"

    extract_memories("I fly to Lisbon tomorrow.", generate, [])

    assert prompts and spoken_date(local_now()) in prompts[0]
    assert "{today}" not in prompts[0]


# ---------------------------------------------------------------------------
# 2. Accepting an idea the owner carries out gets preparation, not a refusal
# ---------------------------------------------------------------------------


def test_an_accepted_prospect_prepares_what_only_the_user_can_do():
    from memorizz.prospection.engine import ACT_PREFIX

    assert "don't refuse it" in ACT_PREFIX
    assert "prepare what they need" in ACT_PREFIX
    assert "say what is left for them to do" in ACT_PREFIX


# ---------------------------------------------------------------------------
# 3. The web tools are read-only (Tier 0)
# ---------------------------------------------------------------------------


def test_the_web_tools_are_declared_read_only_and_rated_tier_0():
    from memorizz.prospection.guard import tool_risk_tier

    web = Mock()
    web.get_provider_name.return_value = "dummy"
    web.get_config.return_value = {}
    agent = MemAgent(instruction="Researcher", internet_access_provider=web)

    for name in ("internet_search", "open_web_page"):
        if name not in agent.tool_manager.tools:
            continue
        policy = agent.tool_manager.get_tool_policy(name)
        assert policy["side_effects"] is False
        assert policy["deterministic"] is False
        assert "internet" in policy["domains"]
        tier, declared, _ = tool_risk_tier(agent, name)
        assert (tier, declared) == (0, True)
    assert "internet_search" in agent.tool_manager.tools


# ---------------------------------------------------------------------------
# 4. The semantic cache can serve an agent with memory
# ---------------------------------------------------------------------------


def _preflight(policies):
    host = SimpleNamespace(
        completion_policy=SimpleNamespace(enabled=False, require_tool_calls=False),
        semantic_tool_router=SimpleNamespace(
            preview=lambda query, user_id=None: list(policies)
        ),
        tool_manager=SimpleNamespace(get_tool_policy=lambda name: policies[name]),
    )
    return MemAgent._semantic_cache_preflight_bypass(host, "What did I say?")


def test_the_agents_own_memory_tools_do_not_skip_the_cache_lookup():
    memory_only = {"side_effects": True, "domains": ("memory",)}

    assert _preflight({"remember": memory_only, "update_persona": memory_only}) is None


def test_a_tool_that_also_reaches_outside_memory_still_skips_it():
    assert (
        _preflight(
            {
                "exa_save_webset_to_memory": {
                    "side_effects": True,
                    "domains": ("internet", "memory"),
                }
            }
        )
        == "side_effecting_tool_candidate"
    )
    assert (
        _preflight(
            {
                "forget_all": {
                    "side_effects": True,
                    "requires_approval": True,
                    "domains": ("memory",),
                }
            }
        )
        == "side_effecting_tool_candidate"
    )


def _quiet_turn_end(agent, monkeypatch):
    for name in (
        "_emit_memory_reference_trace",
        "_record_interaction",
        "_schedule_background_compaction",
        "_note_turn_for_consolidation",
        "_note_turn_for_persona_learning",
        "_note_turn_for_routing",
        "_note_turn_for_prospection",
        "_note_tools_offered",
    ):
        monkeypatch.setattr(agent, name, lambda *args, **kwargs: None)


@pytest.mark.parametrize(
    "bypass, written", [("side_effecting_tool_candidate", False), (None, True)]
)
def test_a_turn_whose_lookup_was_skipped_is_not_written(
    memagent_with_mocks, monkeypatch, bypass, written
):
    agent = memagent_with_mocks
    agent.cache_manager.enabled = True
    agent.cache_manager.get_cached_response = Mock(return_value=None)
    agent.cache_manager.cache_response = Mock()
    agent._semantic_cache_preflight_bypass = lambda query, user_id=None: bypass
    _quiet_turn_end(agent, monkeypatch)

    metadata, _ = agent._begin_turn_cache_lookup("q", "thread-1", None, None)
    agent._finish_turn("q", "answer", "memory-1", "thread-1", None, metadata)

    assert agent.cache_manager.cache_response.called is written


# ---------------------------------------------------------------------------
# 5. remember() files a stated procedure as a conversation does
# ---------------------------------------------------------------------------


def _agent(provider, name="workshop"):
    return MemAgent(
        llm_config=LLM,
        memory_provider=provider,
        name=name,
        memory_ids=["agent-memory"],
        application_mode="assistant",
    )


def test_remember_asks_the_procedure_reader_when_the_router_is_unsure(
    provider, monkeypatch
):
    agent = _agent(provider)
    monkeypatch.setattr(agent, "_extraction_gate", lambda text: None)
    monkeypatch.setattr(
        agent,
        "_route_memory",
        lambda text, memory_id: {"memory_type": "knowledge_base", "confidence": 0.1},
    )
    filed = []

    def file_procedures(text, **kwargs):
        filed.append(text)
        return [{"name": "Intro messages"}]

    monkeypatch.setattr(agent, "_file_stated_procedures", file_procedures)

    receipt = agent.remember(
        "When I write an intro message, keep it to three lines and end with a question.",
        memory_id="agent-memory",
    )

    assert filed and receipt["memory_type"] == "procedure"
    assert receipt["procedures"] == [{"name": "Intro messages"}]


def test_remember_sends_a_gated_procedure_straight_to_procedure_filing(
    provider, monkeypatch
):
    agent = _agent(provider)
    monkeypatch.setattr(
        agent,
        "_extraction_gate",
        lambda text: {"kind": "procedure", "kind_confidence": 0.9},
    )

    def no_router(*args, **kwargs):
        raise AssertionError("the router is not asked about a gated procedure")

    monkeypatch.setattr(agent, "_route_memory", no_router)
    monkeypatch.setattr(
        agent, "_file_stated_procedures", lambda text, **kwargs: [{"name": "Deploys"}]
    )

    receipt = agent.remember(
        "To deploy: run the tests, tag, then push.", memory_id="agent-memory"
    )

    assert receipt["memory_type"] == "procedure"


# ---------------------------------------------------------------------------
# 6. A stated procedure's condition reads as one clause
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "when, expected",
    [
        ("writing an intro message", "When writing an intro message"),
        ("when the user asks to deploy", "When the user asks to deploy"),
        ("For intro messages on Dana's behalf.", "For intro messages on Dana's behalf"),
        ("Instagram captions", "When Instagram captions"),
        ("", ""),
        (None, ""),
    ],
)
def test_a_procedure_condition_gets_exactly_one_leading_word(when, expected):
    from memorizz.memagent.memory_routing import procedure_condition

    assert procedure_condition(when) == expected


def test_a_procedure_note_has_no_doubled_when():
    from memorizz.memagent.memory_routing import procedure_text

    text = procedure_text(
        {"name": "Intros", "when": "when writing an intro", "steps": ["Keep it short"]}
    )

    assert text == "Procedure: Intros (when writing an intro). 1. Keep it short."


# ---------------------------------------------------------------------------
# 7. LiveKit's early answers are turned off the current way
# ---------------------------------------------------------------------------


def test_livekit_early_answers_off_with_turn_handling_when_the_sdk_has_it():
    from memorizz.voice.providers.livekit import _no_early_answers

    class Current:
        def __init__(self, *, stt=None, turn_handling=None):
            pass

    class Older:
        def __init__(self, *, stt=None, preemptive_generation=True):
            pass

    assert _no_early_answers(Current) == {
        "turn_handling": {"preemptive_generation": {"enabled": False}}
    }
    assert _no_early_answers(Older) == {"preemptive_generation": False}


# ---------------------------------------------------------------------------
# 8. add_knowledge hands an agent a document
# ---------------------------------------------------------------------------


def test_add_knowledge_attaches_text_and_saves_the_agent(provider):
    agent = _agent(provider, "kb-text")
    agent.save()

    kb_id = agent.add_knowledge(
        "The workshop starts at 10:00 in Room 4.\nBring a laptop.", embeddings="off"
    )

    assert kb_id in agent.knowledge_base_ids
    stored = provider.retrieve_memagent(agent.agent_id)
    assert kb_id in (getattr(stored, "knowledge_base_ids", None) or [])


def test_add_knowledge_turns_on_knowledge_base_recall(provider):
    from memorizz.enums import MemoryType

    agent = MemAgent(
        llm_config=LLM,
        memory_provider=provider,
        name="kb-recall",
        memory_types=["conversation_memory"],
    )
    agent.save()

    agent.add_knowledge("Doors open at 09:30.", embeddings="off")

    assert MemoryType.KNOWLEDGE_BASE in agent.active_memory_types
    reloaded = MemAgent.load(agent.agent_id, memory_provider=provider)
    assert MemoryType.KNOWLEDGE_BASE in reloaded.active_memory_types
    context = reloaded._build_context("When do doors open?", "agent-memory")
    assert any(
        row.get("source") == "knowledge_base"
        for row in context.get("retrieved_memories") or []
    )


def test_add_knowledge_reads_a_file_by_its_path(provider, tmp_path):
    notes = tmp_path / "agenda.md"
    notes.write_text("# Agenda\n\nLunch is at 13:00.\n")
    agent = _agent(provider, "kb-file")
    agent.save()

    kb_id = agent.add_knowledge(str(notes), embeddings="off")
    again = agent.add_knowledge(notes, embeddings="off")

    assert {kb_id, again} <= set(agent.knowledge_base_ids)


def test_add_knowledge_refuses_nothing_and_a_missing_file(provider, tmp_path):
    agent = _agent(provider, "kb-empty")

    with pytest.raises(ValueError):
        agent.add_knowledge("   ")
    with pytest.raises(FileNotFoundError):
        agent.add_knowledge(tmp_path / "missing.pdf")


# ---------------------------------------------------------------------------
# 9. A placeholder automation is refused before anyone is asked to approve it
# ---------------------------------------------------------------------------


def test_argument_refusal_follows_wrapped_tools_and_turns_errors_into_reasons():
    import functools

    def check(arguments):
        if arguments.get("name") == "bad":
            return "Give the job a real name."
        if arguments.get("name") == "boom":
            raise ValueError("Unknown time zone")
        return None

    @checks_arguments(check)
    def tool(name: str) -> str:
        return name

    @functools.wraps(tool)
    def wrapper(*args, **kwargs):
        return tool(*args, **kwargs)

    assert argument_refusal(wrapper, {"name": "bad"}) == "Give the job a real name."
    assert argument_refusal(wrapper, {"name": "boom"}) == "Unknown time zone"
    assert argument_refusal(wrapper, {"name": "Weekly digest"}) is None
    assert argument_refusal(len, {"name": "bad"}) is None


class _Jobs:
    def __init__(self):
        self.created = []

    def create_job(self, job):
        self.created.append(job)
        return job

    def list_jobs(self, agent_id=None, enabled=None):
        return []


@pytest.mark.parametrize(
    "arguments",
    [
        {
            "name": "noop",
            "query_template": "Summarise my week",
            "schedule_type": "cron",
            "cron_expr": "0 9 * * 1",
        },
        {
            "name": "Weekly digest",
            "query_template": "",
            "schedule_type": "cron",
            "cron_expr": "0 9 * * 1",
        },
        {
            "name": "Weekly digest",
            "query_template": "Summarise my week",
            "schedule_type": "cron",
            "cron_expr": "0 9 * * 1",
            "timezone": "Mars/Olympus",
        },
    ],
)
def test_the_new_job_check_refuses_placeholders_and_bad_schedules(
    monkeypatch, arguments
):
    monkeypatch.setattr(
        "memorizz.memagent.managers.automation_manager.get_automation_store",
        lambda _provider: _Jobs(),
    )
    agent = MemAgent(memory_provider=object())
    create = agent.tool_manager.get_tool_callable("automation_create_job")

    assert argument_refusal(create, arguments)


def test_a_real_job_passes_the_check(monkeypatch):
    monkeypatch.setattr(
        "memorizz.memagent.managers.automation_manager.get_automation_store",
        lambda _provider: _Jobs(),
    )
    agent = MemAgent(memory_provider=object())
    create = agent.tool_manager.get_tool_callable("automation_create_job")

    assert (
        argument_refusal(
            create,
            {
                "name": "Weekly digest",
                "query_template": "Summarise my week",
                "schedule_type": "cron",
                "cron_expr": "0 9 * * 1",
                "timezone": "Europe/London",
            },
        )
        is None
    )
