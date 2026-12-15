"""The memory manager in the console: the agent form's picker, the
Fine-tuning page's API for a manager dataset, the questions a manager asks
(the bell and the Learning page) and its calls. No model is loaded."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from memorizz import memory_manager as mm  # noqa: E402
from memorizz.memagent import MemAgent  # noqa: E402
from memorizz.ui import inbox, state  # noqa: E402
from memorizz.ui.app import create_app  # noqa: E402

from .test_memory_manager import (  # noqa: E402, F401
    _agent,
    _facts,
    _Manager,
    _offline,
    _ops,
    _provider,
    _say,
    work_dir,
)
from .test_ui_agent_templates import _form  # noqa: E402
from .test_ui_agent_templates import _Provider as _FormProvider  # noqa: E402

pytestmark = pytest.mark.unit


# -- the agent form ------------------------------------------------------------


@pytest.fixture
def form(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path))
    provider = _FormProvider()
    client = TestClient(create_app(), follow_redirects=False)
    with monkeypatch.context() as patcher:
        patcher.setitem(state._state, "provider", provider)
        patcher.setitem(state._state, "provider_type", "filesystem")
        patcher.setitem(state._state, "connection_info", {"path": "/data/memory"})
        yield client, provider


def _created(client, provider, **fields):
    response = client.post("/agents/new", data=_form(memory_models_form="1", **fields))
    assert response.status_code == 302, response.text
    return provider.agents[response.headers["location"].split("/")[2]]


def test_the_form_offers_a_memory_manager(form):
    client, _ = form
    html = client.get("/agents/new").text
    assert 'id="memory_manager"' in html
    assert "None: the background model extracts facts" in html
    assert "The fine-tuned manager in use (none swapped in yet)" in html
    assert '<option value="folder" >A model folder on this machine…</option>' in html
    # The folder field shows only for that choice.
    assert 'id="memory-manager-folder-row" hidden' in html


def test_the_manager_in_use_or_a_folder_is_saved_and_shown_again(form, tmp_path):
    client, provider = form
    agent = _created(client, provider, memory_manager="finetuned")
    assert agent.memory_manager == {"backend": "finetuned", "model": "active"}
    html = client.get(f"/agents/{agent.agent_id}/edit").text
    assert '<option value="finetuned" selected>' in html

    folder = str(tmp_path / "manager")
    client.post(
        f"/agents/{agent.agent_id}/edit",
        data=_form(
            memory_models_form="1",
            memory_manager="folder",
            memory_manager_folder=folder,
        ),
    )
    agent = provider.agents[agent.agent_id]
    assert agent.memory_manager == {"backend": "local", "model": folder}
    html = client.get(f"/agents/{agent.agent_id}/edit").text
    assert '<option value="folder" selected>' in html
    assert f'value="{folder}"' in html
    assert 'id="memory-manager-folder-row" hidden' not in html

    client.post(
        f"/agents/{agent.agent_id}/edit",
        data=_form(memory_models_form="1", memory_manager=""),
    )
    assert provider.agents[agent.agent_id].memory_manager is None


def test_a_folder_choice_needs_its_folder(form):
    client, provider = form
    before = len(provider.agents)
    response = client.post(
        "/agents/new",
        data=_form(memory_models_form="1", memory_manager="folder"),
    )
    assert response.status_code == 200
    assert "give the folder of the model" in response.text
    assert len(provider.agents) == before


def test_a_manager_set_in_code_stays_when_the_form_is_saved(form):
    client, provider = form
    agent = _created(client, provider)
    agent.memory_manager = {"backend": "custom", "model": "my_manager"}
    html = client.get(f"/agents/{agent.agent_id}/edit").text
    assert "Set in code: custom · my_manager" in html
    client.post(
        f"/agents/{agent.agent_id}/edit",
        data=_form(memory_models_form="1", memory_manager="code:custom · my_manager"),
    )
    assert provider.agents[agent.agent_id].memory_manager == {
        "backend": "custom",
        "model": "my_manager",
    }
    # A form from before the picker changes nothing either.
    client.post(f"/agents/{agent.agent_id}/edit", data=_form())
    assert provider.agents[agent.agent_id].memory_manager["backend"] == "custom"


# -- the Fine-tuning page's API ------------------------------------------------


@pytest.fixture
def console(work_dir, monkeypatch):
    monkeypatch.setenv("MEMORIZZ_HOME", str(work_dir / "home"))
    provider = _provider(work_dir)
    inbox.clear_cache()
    with patch.dict(
        state._state,
        {"provider": provider, "provider_type": "filesystem", "connection_info": {}},
    ):
        yield TestClient(create_app(), follow_redirects=False), provider
    inbox.clear_cache()


def test_the_page_builds_a_manager_dataset(console):
    client, _ = console
    page = client.get("/fine-tuning")
    assert page.status_code == 200 and "finetune_manager.js" in page.text
    overview = client.get("/api/finetune/overview").json()
    assert "memory_manager" in {task["task"] for task in overview["tasks"]}
    contract = overview["manager_contract"]
    assert contract["turn_system"] == mm.TURN_SYSTEM
    assert contract["lfm3_targets"][:4] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert contract["defaults"]["lora_r"] == 16
    assert {s["name"] for s in overview["manager_scenarios"]} >= {
        "retain_event",
        "noop_other_person",
        "duplicate",
    }

    dataset = client.post(
        "/api/finetune/datasets", json={"kind": "manager", "task": "memory_manager"}
    ).json()
    url = f"/api/finetune/datasets/{dataset['dataset_id']}"
    started = client.post(
        url + "/generate",
        json={"count": 24, "scenarios": ["retain_event", "noop_other_person"]},
    )
    assert started.status_code == 200, started.text
    job = started.json()["job_id"]
    for _ in range(200):
        state_ = client.get(f"/api/finetune/jobs/{job}").json()
        if state_["status"] != "running":
            break
    assert state_["status"] == "succeeded", state_
    listing = client.get(url + "/examples?limit=50").json()
    assert listing["total"] >= 20
    assert {e["case_type"] for e in listing["examples"]} == {
        "retain_event",
        "noop_other_person",
    }

    # One written by hand: checked like a model's reply.
    bad = client.post(
        url + "/examples",
        json={
            "input": {"task": "turn", "today": "2026-04-20", "user": "hi"},
            "label": {"operations": [{"op": "RETAIN", "content": "x"}]},
        },
    )
    assert bad.status_code == 400
    good = client.post(
        url + "/examples",
        json={
            "input": {
                "task": "turn",
                "today": "2026-04-20",
                "memories": [],
                "user": "I moved to Bristol",
            },
            "label": {
                "operations": [
                    {"op": "RETAIN", "type": "semantic", "content": "Lives in Bristol"}
                ]
            },
        },
    )
    assert good.status_code == 200, good.text

    # The export is the pairs the trainer reads, with reasoning off.
    preview = client.get(url + "/preview").json()
    row = preview["rows"][0]
    assert preview["format"] == "chat"
    assert [m["role"] for m in row["prompt"]] == ["system", "user"]
    assert row["chat_template_kwargs"] == {"enable_thinking": False}
    assert json.loads(row["completion"][0]["content"])["operations"]


def test_trying_a_manager_without_one_says_so(console):
    client, _ = console
    none_yet = client.post(
        "/api/finetune/manager/try", json={"user": "I live in Leeds"}
    )
    assert none_yet.status_code == 400
    missing = client.post(
        "/api/finetune/manager/try",
        json={"user": "I live in Leeds", "model": "/nowhere/at/all"},
    )
    assert missing.status_code == 400 and "No model folder" in missing.json()["detail"]


def test_a_logged_call_is_corrected_and_becomes_an_example(console, work_dir):
    client, provider = console
    manager = _Manager(
        {
            "moved to Leeds": _ops(
                {
                    "op": "RETAIN",
                    "type": "semantic",
                    "content": "Brother lives in Leeds",
                }
            )
        }
    )
    agent = _agent(work_dir, manager, memory_provider=provider)
    _say(agent, "My brother just moved to Leeds")
    agent.close()

    calls = client.get("/api/finetune/manager/calls?agent_id=agent-1").json()
    (call,) = calls["rows"]
    assert calls["totals"]["calls"] == 1
    assert call["user"] == "My brother just moved to Leeds"

    wrong = client.post(
        f"/api/finetune/manager/calls/{call['call_id']}/label",
        json={"operations": [{"op": "RETAIN"}]},
    )
    assert wrong.status_code == 400
    fixed = client.post(
        f"/api/finetune/manager/calls/{call['call_id']}/label",
        json={"operations": [{"op": "NOOP"}], "note": "about someone else"},
    )
    assert fixed.status_code == 200, fixed.text
    assert client.get("/api/finetune/manager/calls?only=labelled").json()["rows"]

    dataset = client.post(
        "/api/finetune/datasets", json={"kind": "manager", "task": "memory_manager"}
    ).json()
    url = f"/api/finetune/datasets/{dataset['dataset_id']}"
    added = client.post(url + "/import-calls").json()
    assert added["added"] == 1
    (example,) = client.get(url + "/examples").json()["examples"]
    assert example["label"]["operations"] == [{"op": "NOOP"}]
    assert example["input"]["user"] == "My brother just moved to Leeds"
    # A second import adds nothing.
    assert client.post(url + "/import-calls").json()["added"] == 0


# -- questions: the bell and the Learning page --------------------------------


def _asking_agent(work_dir, provider):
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
    agent = _agent(work_dir, manager, memory_provider=provider, name="Helper")
    agent.save()
    _say(agent, "I live in Leeds")
    _say(agent, "The weather here in Glasgow is awful")
    return agent


def test_a_question_reaches_the_bell_and_is_answered_on_the_learning_page(
    console, work_dir, monkeypatch
):
    client, provider = console
    agent = _asking_agent(work_dir, provider)
    (question,) = agent.memory_questions()

    items = inbox.build_inbox()
    (item,) = [i for i in items if "memory question" in i["title"]]
    assert item["title"] == "1 memory question to answer"
    assert item["href"].endswith("#memory-manager")

    page = client.get("/learning-control-plane?agent_id=agent-1").text
    assert 'id="memory-manager"' in page
    assert "Do you live in Glasgow now?" in page
    assert "Lives in Leeds" in page
    assert "1 question for you" in page
    # Its calls are listed with what it wrote.
    assert "ASK_USER" in page and "RETAIN" in page

    monkeypatch.setattr(MemAgent, "load", classmethod(lambda cls, *a, **k: agent))
    data = {"agent_id": "agent-1", "question_id": question["question_id"]}
    empty = client.post(
        "/learning-control-plane/manager-answer", data={**data, "answer": "replace"}
    )
    assert empty.status_code == 303
    assert (
        "Write what the memory should say"
        in client.get("/learning-control-plane?agent_id=agent-1").text
    )
    assert agent.memory_questions()

    done = client.post(
        "/learning-control-plane/manager-answer",
        data={
            **data,
            "answer": "replace",
            "content": "Lives in Glasgow (previously Leeds)",
        },
    )
    assert done.status_code == 303
    assert _facts(agent)["lives_in_leeds"]["value"] == (
        "Lives in Glasgow (previously Leeds)"
    )
    assert agent.memory_questions() == []
    assert not [i for i in inbox.build_inbox() if "memory question" in i["title"]]
    page = client.get("/learning-control-plane?agent_id=agent-1").text
    assert "Memory replaced; the old value is in its history" in page
    assert "question for you" not in page
    agent.close()


def test_keeping_the_memory_closes_the_question(console, work_dir, monkeypatch):
    client, provider = console
    agent = _asking_agent(work_dir, provider)
    (question,) = agent.memory_questions()
    monkeypatch.setattr(MemAgent, "load", classmethod(lambda cls, *a, **k: agent))
    client.post(
        "/learning-control-plane/manager-answer",
        data={
            "agent_id": "agent-1",
            "question_id": question["question_id"],
            "answer": "keep",
            "content": "ignored",
        },
    )
    assert agent.memory_questions() == []
    assert _facts(agent)["lives_in_leeds"]["value"] == "Lives in Leeds"
    agent.close()


# -- the playground: the Agent card and a turn's activity ----------------------


def test_the_playground_names_the_decision_model_and_the_memory_manager(form):
    from memorizz.ui.routers.agents_crud import agent_memory_models

    client, provider = form
    plain = _created(client, provider)
    assert agent_memory_models(plain) == {"decision": None, "manager": None}
    html = client.get(f"/agents/{plain.agent_id}/playground").text
    assert f'Off · <a href="/agents/{plain.agent_id}/edit#decision-model">' in html
    assert f'Off · <a href="/agents/{plain.agent_id}/edit#memory-manager">' in html

    provider.agents.clear()
    agent = _created(
        client,
        provider,
        decision_model="d1",
        decision_extraction_gate="on",
        decision_read_routing="on",
        memory_manager="finetuned",
    )
    facts = agent_memory_models(agent)
    assert facts["decision"]["label"].startswith("Liquid d1 on this machine")
    assert facts["decision"]["features"] == ["extraction gate", "read routing"]
    assert facts["manager"] == {
        "label": "fine-tuned manager in use",
        "title": "",
        "note": "",
    }
    html = client.get(f"/agents/{agent.agent_id}/playground").text
    assert "<dt>Decision model</dt>" in html and "<dt>Memory manager</dt>" in html
    assert f'href="/agents/{agent.agent_id}/edit#decision-model"' in html
    assert "extraction gate · read routing" in html
    assert "fine-tuned manager in use</a>" in html
    assert (
        f'href="/learning-control-plane?agent_id={agent.agent_id}#memory-manager"'
        in html
    )
    # The page asks for a turn's late steps only when a model takes part.
    assert 'const PG_MEMORY_MODELS = {"decision": true, "manager": true};' in html


def _bundle(events, **fields):
    from memorizz.ui.routers.playground import _serialize_thread_message

    return _serialize_thread_message(
        {
            "role": "tool",
            "content": json.dumps({"type": "trace_bundle", "events": events}),
            **fields,
        }
    )


def _late(kind, feature, model, root="root-1", **attributes):
    """A step made after the reply, as the trace store keeps it."""
    return {
        "event_kind": kind,
        "event_id": f"ev-{kind}-{feature}".replace(" ", "-"),
        "root_trace_id": root,
        "turn_id": "turn-1",
        "status": attributes.pop("status", "success"),
        "duration_ms": attributes.pop("duration_ms", 1003.086),
        "attributes": {
            "decision_feature": feature,
            "decision_model": model,
            "decision_background": True,
            **attributes,
        },
    }


def test_a_step_made_after_the_reply_reads_as_what_it_was():
    gate = _bundle(
        [
            _late(
                "model_decision",
                "extraction gate",
                "Liquid d1 on this machine · LiquidAI/d1-2B",
                decision_answers=["durable 0.19 · kind: fact 0.54"],
                decision_count=1,
            )
        ]
    )["trace_events"][0]
    assert gate["trace_kind"] == "model_decision"
    assert gate["title"] == "Decision · extraction gate"
    assert gate["content"].split("\n") == [
        "Liquid d1 on this machine · LiquidAI/d1-2B",
        "durable 0.19 · kind: fact 0.54",
        "1.00 s · after the reply",
    ]
    assert gate["decision"] == {
        "feature": "extraction gate",
        "answer": "durable 0.19 · kind: fact 0.54",
        "after_reply": True,
        "load": False,
    }
    # The row opens its own step in Traces.
    assert gate["event_id"] == "ev-model_decision-extraction-gate"

    manager = _bundle(
        [
            _late(
                "model_decision",
                "memory manager",
                "manager-v2",
                decision_answers=["RETAIN · 1 skipped"],
                decision_details=[
                    "RETAIN episodic · applied",
                    "REFINE semantic · skipped · the value did not change",
                ],
                duration_ms=7526.955,
            )
        ]
    )["trace_events"][0]
    assert manager["title"] == "Memory manager"
    assert manager["content"].split("\n") == [
        "manager-v2",
        "RETAIN episodic · applied",
        "REFINE semantic · skipped · the value did not change",
        "7.53 s · after the reply",
    ]
    assert manager["decision"]["answer"] == "RETAIN · 1 skipped"

    failed = _bundle(
        [_late("model_decision", "memory manager", "manager-v2", status="error")]
    )["trace_events"][0]
    assert failed["outcome"] == "error"

    load = _bundle(
        [_late("model_load", "memory manager", "manager-v2", duration_ms=31838.4)]
    )["trace_events"][0]
    assert load["title"] == "Model load · manager-v2"
    assert load["content"].split("\n") == [
        "First use in this process, for memory manager",
        "31.8 s · after the reply",
    ]
    assert load["decision"]["load"] is True


def test_a_decision_made_in_the_turn_reads_the_same_way():
    """One made during the turn is stored with a title and its fields as
    JSON; the row shows the answer, not the JSON."""
    step = _bundle(
        [
            {
                "trace_kind": "model_decision",
                "title": "Decision · read routing",
                "trace_id": "decision:abc",
                "root_trace_id": "root-1",
                "duration_ms": 802.394,
                "status": "success",
                "content": json.dumps(
                    {
                        "answers": ["episodic 0.85 · semantic 0.51"],
                        "decision_answer": "episodic 0.85 · semantic 0.51",
                        "decision_feature": "read routing",
                        "decision_model": "Liquid d1 on this machine · LiquidAI/d1-2B",
                    }
                ),
            },
            {"trace_kind": "model_call", "title": "Model call", "content": "{}"},
        ]
    )["trace_events"]
    assert step[0]["content"].split("\n") == [
        "Liquid d1 on this machine · LiquidAI/d1-2B",
        "episodic 0.85 · semantic 0.51",
        "802 ms",
    ]
    assert step[0]["decision"]["after_reply"] is False
    assert step[0]["trace_id"] == "decision:abc"
    # Any other step is left as it was.
    assert "decision" not in step[1] and step[1]["content"] == "{}"


def test_a_turn_is_one_activity_block_with_its_late_steps_at_the_end():
    from memorizz.ui.routers.playground import _fold_late_steps

    turn = _bundle(
        [
            {
                "trace_kind": "turn_start",
                "title": "Agent turn started",
                "root_trace_id": "root-1",
            },
            {
                "trace_kind": "model_call",
                "title": "Model call",
                "root_trace_id": "root-1",
            },
        ]
    )
    other = _bundle(
        [
            {
                "trace_kind": "turn_start",
                "title": "Agent turn started",
                "root_trace_id": "root-2",
            },
            {
                "trace_kind": "model_call",
                "title": "Model call",
                "root_trace_id": "root-2",
            },
        ]
    )
    gate = _bundle(
        [
            _late(
                "model_decision",
                "extraction gate",
                "d1",
                decision_answers=["durable 0.6"],
            )
        ]
    )
    answer = _bundle(
        [
            _late(
                "model_decision",
                "memory manager",
                "manager-v2",
                decision_answers=["RETAIN"],
            )
        ]
    )
    # A load is written when its call ends, so it is stored after the answer.
    load = _bundle([_late("model_load", "memory manager", "manager-v2")])
    orphan = _bundle([_late("model_decision", "extraction gate", "d1", root="root-9")])
    user = {"role": "user", "content": "hello"}

    # A late step can be stored a moment before the turn's own record.
    folded = _fold_late_steps([user, gate, turn, answer, load, other, orphan])

    assert folded == [user, turn, other, orphan]
    assert [event["title"] for event in turn["trace_events"]] == [
        "Agent turn started",
        "Model call",
        "Decision · extraction gate",
        "Model load · manager-v2",
        "Memory manager",
    ]
    assert turn["content"] == "Trace events (5)"
    assert len(other["trace_events"]) == 2
    # A turn whose own record is not on the page keeps its late step.
    assert [event["title"] for event in orphan["trace_events"]] == [
        "Decision · extraction gate"
    ]


def test_the_trace_says_what_became_of_each_operation(work_dir):
    reply = mm.ManagerReply(
        task="turn",
        today="2026-04-20",
        memories=[],
        raw="{}",
        operations=[],
        checked=[
            mm.CheckedOp(
                {"op": "RETAIN", "type": "episodic", "content": "Ran a 10k"}, "applied"
            ),
            mm.CheckedOp(
                {"op": "REFINE", "id": "m1", "type": "semantic", "content": "x"},
                "skip",
                "the value did not change",
            ),
            mm.CheckedOp({"op": "NOOP"}, "noop"),
            mm.CheckedOp(
                {"op": "RETAIN", "type": "episodic", "content": "Ran", "when": "x"},
                "applied",
                "the time words 'last Tuesday' are not in the message: "
                "stored without a date",
            ),
        ],
    )
    assert reply.details() == [
        "RETAIN episodic · applied",
        "REFINE semantic · skipped · the value did not change",
        "NOOP · nothing to do",
        # A reason that quotes the model's words is kept without them.
        "RETAIN episodic · applied · the time words are not in the message: "
        "stored without a date",
    ]
    # Never the memory's text.
    assert "10k" not in " ".join(reply.details())

    # A managed turn stores them with its memory-manager step.
    agent = _agent(
        work_dir,
        _Manager(
            {
                "Bristol": _ops(
                    {"op": "RETAIN", "type": "semantic", "content": "Lives in Bristol"}
                )
            }
        ),
    )
    seen = []
    with patch.object(
        MemAgent, "_record_decision_event", lambda self, **step: seen.append(step)
    ):
        _say(agent, "I live in Bristol")
    step = next(
        step
        for step in seen
        if step["kind"] == "model_decision"
        and step["attributes"]["decision_feature"] == "memory manager"
    )
    assert step["attributes"]["decision_details"] == ["RETAIN semantic · applied"]
    assert step["answers"] == ["RETAIN"]
    # The trace store takes the step as it is written after a reply.
    from memorizz.observability.models import validate_attributes

    validate_attributes(
        {
            **step["attributes"],
            "decision_background": True,
            "decision_answers": step["answers"],
        }
    )


def test_a_page_can_tell_that_a_turn_is_still_being_written(work_dir):
    from memorizz.memagent import core

    agent = _agent(work_dir, None)
    provider = agent.memory_provider
    assert core.memory_writes_pending(provider, agent.agent_id, "mem-1") is False
    upkeep = agent._upkeep()
    with upkeep.lock:
        upkeep.routing_draining.add(("mem-1", None))
    assert core.memory_writes_pending(provider, agent.agent_id, "mem-1") is True
    assert core.memory_writes_pending(provider, agent.agent_id, "mem-2") is False
    assert core.memory_writes_pending(provider, "another-agent", "mem-1") is False
    with upkeep.lock:
        upkeep.routing_draining.discard(("mem-1", None))
        upkeep.routing[("mem-1", "u1")] = [{"text": "queued"}]
    assert core.memory_writes_pending(provider, agent.agent_id, "mem-1") is True
    assert core.memory_writes_pending(None, agent.agent_id, "mem-1") is False


def test_a_managed_turn_leaves_its_manager_step_in_the_trace_store(work_dir):
    """Through the real trace store, which refuses a field it does not know:
    the step written after the reply is there, and the page lists it."""
    from memorizz.ui.routers import playground

    agent = _agent(
        work_dir,
        _Manager(
            {
                "Bristol": _ops(
                    {"op": "RETAIN", "type": "semantic", "content": "Lives in Bristol"}
                )
            }
        ),
    )
    _say(agent, "I live in Bristol")
    with patch.dict(state._state, {"provider": agent.memory_provider}):
        bundles = playground._fold_late_steps(
            [
                playground._serialize_thread_message(row)
                for row in playground._load_thread_trace_bundles(
                    agent_id=agent.agent_id, memory_id="memory-1"
                )
            ]
        )
    steps = [
        event
        for bundle in bundles
        for event in bundle["trace_events"]
        if (event.get("decision") or {}).get("feature") == "memory manager"
    ]
    assert len(steps) == 1, [b["trace_events"] for b in bundles]
    assert steps[0]["title"] == "Memory manager"
    assert "RETAIN semantic · applied" in steps[0]["content"].split("\n")
    assert steps[0]["decision"]["answer"] == "RETAIN"
    assert steps[0]["decision"]["after_reply"] is True
