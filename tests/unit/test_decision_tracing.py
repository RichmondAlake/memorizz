"""Decision-model calls in the trace: what asked, which model, its answer."""

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from memorizz import decision_models as dm
from memorizz.memagent import MemAgent
from memorizz.memory_provider import FileSystemConfig, FileSystemProvider
from memorizz.observability import build_causal_waterfall
from memorizz.observability.models import TraceEventV3
from memorizz.observability.normalization import TRACE_METADATA_FIELDS
from memorizz.ui.observability_view import timeline_group
from memorizz.ui.waterfall_view import waterfall_view

SECRET = "PRIVATE-TEXT the model read"


def _judge(state, questions):
    """A custom decision model: yes to everything, the first option of a choice."""
    out = {}
    for name, question in questions.items():
        if question["type"] == "noul":
            out[name] = {"type": "noul", "noul": 0.9}
        else:
            out[name] = {"type": "choice", "choice": next(iter(question["criteria"]))}
    return out


def _decider():
    return dm.Decider(dm.DecisionModelConfig.from_value(_judge))


class _Model:
    model = "stub"

    def generate(self, messages, tools=None, **kwargs):
        return "ok"


class _Embedder:
    def get_embedding(self, text):
        return [0.0, 1.0]

    def get_dimensions(self):
        return 2


def _agent(tmp_path: Path) -> MemAgent:
    provider = FileSystemProvider(
        FileSystemConfig(
            root_path=tmp_path / "memory",
            embedding_provider=_Embedder(),
            use_faiss=False,
            lazy_vector_indexes=True,
        )
    )
    return MemAgent(
        model=_Model(),
        memory_provider=provider,
        memory_ids=["memory-1"],
        auto_register=False,
        agent_id="agent-1",
    )


def test_an_answer_reads_as_one_line():
    kind = dm.choice("Which kind?", {"fact": "a fact", "chatter": "small talk"})
    answers = {
        "durable": {"type": "noul", "noul": 0.934},
        "kind": dm._normalized_answer(kind, {"choice": "fact", "confidence": 0.8}),
        "skipped": {"type": "noul", "refused": True},
    }
    assert dm.answer_summary(answers) == (
        "durable 0.93 · kind: fact 0.80 · skipped: no answer"
    )
    assert dm.answer_summary(None) == ""


def test_an_observed_decider_reports_each_call_without_the_text():
    seen = []
    observed = dm.ObservedDecider(_decider(), "read routing", seen.append)

    answers = observed.decide(SECRET, {"keep": dm.KEEP})
    assert dm.probability_yes(answers["keep"]) == pytest.approx(0.9)
    assert observed.yes(SECRET, dm.KEEP) == pytest.approx(0.9)
    many = observed.decide_many([(SECRET, {"keep": dm.KEEP})] * 3)
    assert len(many) == 3

    assert [call["count"] for call in seen] == [1, 1, 3]
    first = seen[0]
    assert first["feature"] == "read routing" and first["status"] == "success"
    assert first["backend"] == "custom" and "_judge" in first["model"]
    assert first["answers"] == ["keep 0.90"] and first["duration_ms"] >= 0
    assert len(seen[2]["answers"]) == 3
    assert SECRET not in str(seen)
    # The decider's own attributes read through.
    assert observed.backend == "custom" and observed.calls == 5


def test_a_failed_call_is_reported_and_still_raises():
    def broken(state, questions):
        raise RuntimeError("model down")

    seen = []
    observed = dm.ObservedDecider(
        dm.Decider(dm.DecisionModelConfig.from_value(broken)),
        "tool selection",
        seen.append,
    )
    with pytest.raises(RuntimeError):
        observed.decide("x", {"keep": dm.KEEP})
    assert seen[0]["status"] == "error" and seen[0]["answers"] == []


def test_a_report_that_fails_never_breaks_the_decision():
    def report(call):
        raise ValueError("trace store is down")

    observed = dm.ObservedDecider(_decider(), "read routing", report)
    assert observed.yes("x", dm.KEEP) == pytest.approx(0.9)


def test_a_decision_in_a_turn_joins_the_turns_trace(tmp_path):
    agent = _agent(tmp_path)
    agent._begin_trace_turn(None)
    decider = agent._decider(_judge, "read routing")
    before = datetime.now(timezone.utc) - timedelta(milliseconds=2)
    decider.decide(SECRET, dm.READ_ROUTES)

    event = next(
        e for e in agent._stream_trace_events if e["trace_kind"] == "model_decision"
    )
    assert event["title"] == "Decision · read routing"
    assert event["decision_feature"] == "read routing"
    assert event["decision_backend"] == "custom" and event["decision_count"] == 1
    assert event["decision_answer"] == (
        "episodic 0.90 · semantic 0.90 · procedural 0.90"
    )
    assert event["status"] == "success" and event["duration_ms"] >= 0
    assert event["parent_span_id"] == agent._current_root_trace_id
    # Stamped with when the call began, so its bar ends where the call did.
    began = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
    assert before <= began <= datetime.now(timezone.utc)
    assert SECRET not in str(event)
    # Every attribute it carries is one the trace keeps.
    assert {k for k in event if k.startswith("decision_")} <= set(TRACE_METADATA_FIELDS)
    agent.close()


def test_a_decision_after_the_reply_is_written_under_the_same_turn(
    tmp_path, monkeypatch
):
    from memorizz.observability import ObservabilityRecorder

    recorded = []

    def record_event(self, operation, **kwargs):
        recorded.append((self.context.root_trace_id, operation, kwargs))
        return {}

    monkeypatch.setattr(ObservabilityRecorder, "record_event", record_event)
    agent = _agent(tmp_path)
    agent._begin_trace_turn(None)
    agent._current_thread_id = "thread-1"  # a turn always has its thread
    root = agent._current_root_trace_id
    streamed = len(agent._stream_trace_events)
    agent._in_upkeep = True  # what the background worker's context holds
    agent._decider(_judge, "the extraction gate").decide(
        SECRET, {"durable": dm.DURABLE}
    )

    assert len(agent._stream_trace_events) == streamed
    (trace, operation, kwargs) = recorded[0]
    assert trace == root and operation == "decision.extraction_gate"
    assert kwargs["kind"] == "model_decision" and kwargs["status"] == "success"
    assert isinstance(kwargs["timestamp"], datetime)
    attributes = kwargs["attributes"]
    assert attributes["decision_feature"] == "extraction gate"
    assert attributes["decision_background"] is True
    assert attributes["decision_answers"] == ["durable 0.90"]
    # The stored event accepts the kind and every attribute.
    TraceEventV3(
        agent_id="agent-1",
        thread_id="thread-1",
        run_id="run-1",
        turn_id="turn-1",
        root_trace_id=root,
        event_id="e1",
        span_id="e1",
        event_kind="model_decision",
        operation=operation,
        attributes=attributes,
    )
    agent.close()


def test_a_rerank_is_traced_with_its_model_and_how_much_it_read(tmp_path, monkeypatch):
    from memorizz.memagent import core

    monkeypatch.setattr(
        core,
        "_memory_reranker",
        lambda query, **kwargs: lambda texts: [0.5] * len(texts),
    )
    agent = _agent(tmp_path)
    agent._begin_trace_turn(None)
    rerank = agent._recall_reranker("where does Ada work?")
    assert rerank([SECRET, "b", "c"]) == [0.5, 0.5, 0.5]
    event = next(
        e for e in agent._stream_trace_events if e["trace_kind"] == "model_decision"
    )
    assert event["decision_feature"] == "reranking" and event["decision_count"] == 3
    assert event["decision_answer"] == "3 passages scored"
    assert SECRET not in str(event)
    # No reranker: nothing to wrap.
    monkeypatch.setattr(core, "_memory_reranker", lambda query, **kwargs: None)
    assert agent._recall_reranker("q") is None
    agent.close()


def test_the_waterfall_names_the_decision_its_model_and_answer():
    base = dict(root_trace_id="r", turn_id="t")
    events = [
        dict(
            base,
            span_id="root",
            event_id="root-s",
            kind="turn_start",
            timestamp="2026-12-13T10:00:00.000Z",
        ),
        dict(
            base,
            span_id="d1",
            parent_span_id="root",
            event_id="d1-e",
            kind="model_decision",
            status="success",
            timestamp="2026-12-13T10:00:01.000Z",
            duration_ms=70.0,
            decision_feature="read routing",
            decision_model="Liquid d1 on this machine · LiquidAI/d1-2B",
            decision_answer="episodic 0.10 · semantic 0.97 · procedural 0.02",
        ),
    ]
    view = waterfall_view(build_causal_waterfall(events))
    row = next(r for r in view["turns"][0]["rows"] if r["label"] == "Decision")
    assert row["detail"] == (
        "read routing · LiquidAI/d1-2B · "
        "episodic 0.10 · semantic 0.97 · procedural 0.02"
    )
    assert row["lane"] == "model"
    assert timeline_group({"kind": "model_decision"}) == "model"


# -- a model's first-use load is its own event ----------------------------------


def _slow_first_use(load_seconds=0.05):
    """A custom model whose first call "loads" it, the way d1 does."""
    loaded = []

    def model(state, questions):
        if not loaded:
            started_at = datetime.now(timezone.utc)
            time.sleep(load_seconds)
            dm.note_model_load("stub/decision-model", started_at, load_seconds)
            loaded.append(True)
        return _judge(state, questions)

    return model


def test_a_first_use_reports_the_load_apart_from_the_decision():
    seen = []
    observed = dm.ObservedDecider(
        dm.Decider(dm.DecisionModelConfig.from_value(_slow_first_use())),
        "read routing",
        seen.append,
    )
    before = datetime.now(timezone.utc)
    observed.decide(SECRET, dm.READ_ROUTES)
    observed.decide(SECRET, dm.READ_ROUTES)

    first, second = seen
    assert [row["model"] for row in first["loads"]] == ["stub/decision-model"]
    assert first["loads"][0]["duration_ms"] == pytest.approx(50.0)
    # The decision's own time and start exclude the load it waited for.
    assert first["duration_ms"] < 40.0
    assert first["started_at"] >= before + timedelta(milliseconds=50)
    assert second["loads"] == []


def test_loads_are_only_collected_inside_a_block_and_blocks_nest():
    now = datetime.now(timezone.utc)
    dm.note_model_load("nobody is listening", now, 1.0)  # no block: ignored
    with dm.model_loads() as outer:
        dm.note_model_load("a", now, 0.25)
        with dm.model_loads() as inner:
            dm.note_model_load("b", now, 0.5)
        dm.note_model_load("c", now, -1.0)
    assert [row["model"] for row in inner] == ["b"]
    assert [(row["model"], row["duration_ms"]) for row in outer] == [
        ("a", 250.0),
        ("c", 0.0),
    ]


def test_d1_notes_its_load_once_and_not_on_later_calls(monkeypatch):
    calls = []

    def load(model_id):
        calls.append(model_id)
        dm._LOCAL_MODELS[model_id] = object()
        return dm._LOCAL_MODELS[model_id]

    monkeypatch.setattr(dm, "_LOCAL_MODELS", {})
    monkeypatch.setattr(dm, "_load_local_model", load)
    with dm.model_loads() as loads:
        first = dm._local_model("stub/d1")
        assert dm._local_model("stub/d1") is first
    assert calls == ["stub/d1"]
    assert [row["model"] for row in loads] == ["stub/d1"]


def test_a_load_in_a_turn_is_a_trace_event_before_its_decision(tmp_path):
    agent = _agent(tmp_path)
    agent._begin_trace_turn(None)
    agent._decider(_slow_first_use(), "read routing").decide(SECRET, dm.READ_ROUTES)

    kinds = [
        e["trace_kind"]
        for e in agent._stream_trace_events
        if e["trace_kind"] in ("model_load", "model_decision")
    ]
    assert kinds == ["model_load", "model_decision"]
    load, decision = (
        e
        for e in agent._stream_trace_events
        if e["trace_kind"] in ("model_load", "model_decision")
    )
    assert load["title"] == "Model load · stub/decision-model"
    assert load["decision_feature"] == "read routing"
    assert load["duration_ms"] == pytest.approx(50.0)
    assert load["status"] == "success" and "decision_answer" not in load
    assert load["timestamp"] <= decision["timestamp"]
    assert decision["duration_ms"] < 40.0
    assert SECRET not in str(load)
    assert {k for k in load if k.startswith("decision_")} <= set(TRACE_METADATA_FIELDS)


def test_a_model_load_row_says_which_model_and_what_asked():
    base = dict(root_trace_id="r", turn_id="t")
    events = [
        dict(
            base,
            span_id="root",
            event_id="root-s",
            kind="turn_start",
            timestamp="2026-12-13T10:00:00.000Z",
        ),
        dict(
            base,
            span_id="load",
            parent_span_id="root",
            event_id="load-e",
            kind="model_load",
            status="success",
            timestamp="2026-12-13T10:00:01.000Z",
            duration_ms=9000.0,
            decision_feature="read routing",
            decision_model="LiquidAI/d1-2B",
        ),
    ]
    view = waterfall_view(build_causal_waterfall(events))
    row = next(r for r in view["turns"][0]["rows"] if r["label"] == "Model load")
    assert row["detail"] == (
        "LiquidAI/d1-2B · first use in this process · for read routing"
    )
    assert row["lane"] == "model"
    TraceEventV3(
        agent_id="agent-1",
        thread_id="thread-1",
        run_id="run-1",
        turn_id="turn-1",
        root_trace_id="r",
        event_id="e1",
        span_id="e1",
        event_kind="model_load",
        operation="model.load",
        attributes={"decision_model": "LiquidAI/d1-2B", "decision_background": True},
    )
