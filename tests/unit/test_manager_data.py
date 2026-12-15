"""Memory manager blueprints: the same data for a seed, labels that follow
the stated conventions, and a test split built from held-out vocabulary."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from datetime import date

import pytest

from memorizz.finetune.manager_data import (
    CONSOLIDATION_SCENARIOS,
    FACT_KINDS,
    SCENARIOS,
    VOCAB,
    blueprint,
    blueprints,
    pool_for,
)

KEYS = [
    "task",
    "scenario",
    "split",
    "today",
    "memories",
    "user",
    "assistant",
    "operations",
    "keep_words",
]
TURN_MEMORY_KEYS = {"id", "type", "content"}
STORE_MEMORY_KEYS = {"id", "type", "content", "recorded", "event_date"}
DRAWS = 40  # examples drawn per scenario and split


def draw(scenario, task, split="train", n=DRAWS, seed=11):
    rng = random.Random(seed)
    return [blueprint(rng, split=split, task=task, scenario=scenario) for _ in range(n)]


def op_names(example):
    return [op["op"] for op in example["operations"]]


def by_id(example):
    return {m["id"]: m for m in example["memories"]}


@pytest.fixture(scope="module")
def mixed():
    return blueprints(400, seed=5)


# -- determinism and shape --------------------------------------------------


@pytest.mark.unit
def test_the_same_seed_gives_the_same_examples():
    assert blueprints(80, seed=7) == blueprints(80, seed=7)
    assert blueprints(80, seed=7) != blueprints(80, seed=8)
    one, two = random.Random(3), random.Random(3)
    assert [blueprint(one) for _ in range(20)] == [blueprint(two) for _ in range(20)]


@pytest.mark.unit
def test_every_example_has_the_agreed_shape_and_survives_json(mixed):
    for ex in mixed:
        assert list(ex) == KEYS
        assert json.loads(json.dumps(ex)) == ex
        assert ex["task"] in ("turn", "consolidate")
        assert ex["split"] in ("train", "validation", "test")
        date.fromisoformat(ex["today"])
        assert ex["operations"] and isinstance(ex["keep_words"], list)
        ids = [m["id"] for m in ex["memories"]]
        assert len(ids) == len(set(ids))
        if ex["task"] == "turn":
            assert ex["scenario"] in SCENARIOS
            assert ex["user"] and ex["assistant"]
            assert all(set(m) == TURN_MEMORY_KEYS for m in ex["memories"])
        else:
            assert ex["scenario"] in CONSOLIDATION_SCENARIOS
            assert ex["user"] == "" and ex["assistant"] == ""
            assert all(set(m) == STORE_MEMORY_KEYS for m in ex["memories"])
            assert len(ex["memories"]) >= 2


@pytest.mark.unit
def test_the_scenario_weights_are_the_published_ones():
    assert SCENARIOS == {
        "retain_fact": 0.12,
        "retain_pref": 0.07,
        "retain_event": 0.18,
        "retain_two": 0.07,
        "refine": 0.11,
        "correction": 0.07,
        "conflict": 0.07,
        "forget": 0.09,
        "noop_smalltalk": 0.07,
        "noop_known": 0.05,
        "noop_hypothetical": 0.05,
        "noop_other_person": 0.05,
        "multi": 0.05,
        "noop_passing": 0.06,
    }
    assert set(CONSOLIDATION_SCENARIOS) == {
        "noop",
        "duplicate",
        "conflict",
        "old_events",
        "duplicate+old_events",
        "conflict+old_events",
        "duplicate+conflict",
    }


# -- turn scenarios ---------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("split", ["train", "test"])
@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_every_turn_scenario_can_be_drawn_on_demand(scenario, split):
    for ex in draw(scenario, "turn", split):
        assert (ex["task"], ex["scenario"], ex["split"]) == ("turn", scenario, split)
        # The words a rewrite must keep are in the message to begin with.
        assert all(w.lower() in ex["user"].lower() for w in ex["keep_words"])


@pytest.mark.unit
@pytest.mark.parametrize("scenario", [s for s in SCENARIOS if s.startswith("noop_")])
def test_a_noop_scenario_gives_a_single_noop(scenario):
    for ex in draw(scenario, "turn"):
        assert ex["operations"] == [{"op": "NOOP"}]


@pytest.mark.unit
def test_retain_scenarios_store_one_memory_per_fact():
    for ex in draw("retain_fact", "turn"):
        (op,) = ex["operations"]
        assert set(op) == {"op", "type", "content"}
        assert (op["op"], op["type"]) == ("RETAIN", "semantic")
    for ex in draw("retain_pref", "turn"):
        (op,) = ex["operations"]
        assert (op["op"], op["type"]) == ("RETAIN", "procedural")
        assert op["content"] not in {m["content"] for m in ex["memories"]}
    for ex in draw("retain_two", "turn"):
        first, second = ex["operations"]
        assert op_names(ex) == ["RETAIN", "RETAIN"]
        assert first["type"] == second["type"] == "semantic"
        assert first["content"] != second["content"]
        assert len(ex["keep_words"]) == 2


@pytest.mark.unit
def test_an_event_copies_its_time_words_from_the_message():
    examples = draw("retain_event", "turn", n=200)
    whens = []
    for ex in examples:
        (op,) = ex["operations"]
        assert set(op) == {"op", "type", "content", "when"}
        assert (op["op"], op["type"]) == ("RETAIN", "episodic")
        when = op["when"]
        whens.append(when)
        assert when is None or when.lower() in ex["user"].lower()
        assert ex["keep_words"] == ([when] if when else [])
        # The time goes in its own field, never in the stored text.
        assert when is None or when.lower() not in op["content"].lower()
        assert "{when}" not in ex["user"] and " ." not in ex["user"]
    assert None in whens
    assert any(w and w.startswith("last ") for w in whens)
    assert any(w and re.fullmatch(r"on \d{1,2} [A-Z][a-z]+", w) for w in whens)
    assert any(w in ("today", "yesterday", "a week ago") for w in whens)


@pytest.mark.unit
def test_a_change_keeps_history_and_a_correction_does_not():
    for ex in draw("refine", "turn"):
        (op,) = ex["operations"]
        assert set(op) == {"op", "id", "type", "content"}
        assert (op["op"], op["type"]) == ("REFINE", "semantic")
        old = by_id(ex)[op["id"]]["content"]
        history = re.search(r" \(previously (.+)\)$", op["content"])
        # The old value is the one in the stored memory, not the new one.
        assert history and history[1] in old
        assert history[1] not in op["content"][: history.start()]
    for ex in draw("correction", "turn"):
        (op,) = ex["operations"]
        assert (op["op"], op["type"]) == ("REFINE", "semantic")
        assert op["id"] in by_id(ex)
        assert "previously" not in op["content"]
        assert op["content"] != by_id(ex)[op["id"]]["content"]


@pytest.mark.unit
def test_an_unclear_conflict_asks_about_the_stored_memory():
    for ex in draw("conflict", "turn"):
        (op,) = ex["operations"]
        assert set(op) == {"op", "id", "question"}
        assert op["op"] == "ASK_USER"
        stored = by_id(ex)[op["id"]]["content"]
        assert op["question"] == f'I have "{stored}" saved. Has that changed?'


@pytest.mark.unit
def test_forget_names_a_fact_or_a_preference_with_the_fixed_reason():
    for ex in draw("forget", "turn"):
        (op,) = ex["operations"]
        assert op == {"op": "FORGET", "id": op["id"], "reason": "user asked to forget"}
        assert by_id(ex)[op["id"]]["type"] in ("semantic", "procedural")


@pytest.mark.unit
def test_multi_joins_two_scenarios_with_also():
    for ex in draw("multi", "turn"):
        first, second = ex["operations"]
        assert first["op"] in ("RETAIN", "REFINE")
        assert second["op"] in ("RETAIN", "FORGET")
        if second["op"] == "RETAIN":
            assert second["type"] == "procedural"
        assert " Also, " in ex["user"]
        ids = [op["id"] for op in ex["operations"] if "id" in op]
        assert len(ids) == len(set(ids))


# -- consolidation scenarios ------------------------------------------------

STORE_OPS = {
    "noop": ["NOOP"],
    "duplicate": ["MERGE"],
    "conflict": ["RESOLVE"],
    "old_events": ["SUMMARISE"],
    "duplicate+old_events": ["MERGE", "SUMMARISE"],
    "conflict+old_events": ["RESOLVE", "SUMMARISE"],
    "duplicate+conflict": ["MERGE", "RESOLVE"],
}


@pytest.mark.unit
@pytest.mark.parametrize("split", ["train", "test"])
@pytest.mark.parametrize("scenario", list(CONSOLIDATION_SCENARIOS))
def test_every_consolidation_scenario_gives_its_operations(scenario, split):
    for ex in draw(scenario, "consolidate", split):
        assert (ex["task"], ex["scenario"]) == ("consolidate", scenario)
        assert op_names(ex) == STORE_OPS[scenario]
        store, today = by_id(ex), date.fromisoformat(ex["today"])
        named = [i for op in ex["operations"] for i in op.get("ids", [])]
        assert len(named) == len(set(named))  # no memory is tidied twice
        for op in ex["operations"]:
            if op["op"] == "NOOP":
                assert op == {"op": "NOOP"}
                continue
            picked = [store[i] for i in op["ids"]]
            if op["op"] == "MERGE":
                kept, copy = picked
                assert op["type"] == "semantic" and op["content"] == kept["content"]
                assert copy["content"] != kept["content"]
                assert all(
                    w.lower() in copy["content"].lower() for w in ex["keep_words"]
                )
            elif op["op"] == "RESOLVE":
                older, newer = picked
                assert older["recorded"] < newer["recorded"] < ex["today"]
                # The later record wins; the older value is kept as history.
                winner, history = op["content"][:-1].split(" (previously ")
                assert op["content"].endswith(")") and winner == newer["content"]
                assert history in older["content"] and history not in winner
            else:
                assert set(op) == {"op", "ids", "content"} and len(picked) == 3
                months = sorted(m["event_date"][:7] for m in picked)
                assert op["content"].endswith(f" ({months[0]} to {months[-1]})")
                for m in picked:
                    assert m["type"] == "episodic"
                    assert (today - date.fromisoformat(m["event_date"])).days > 90
        merges = [op for op in ex["operations"] if op["op"] == "MERGE"]
        assert len(ex["keep_words"]) == len(merges)


@pytest.mark.unit
def test_conflict_names_one_scenario_per_task():
    rng = random.Random(2)
    asked = blueprint(rng, task="turn", scenario="conflict")
    resolved = blueprint(rng, task="consolidate", scenario="conflict")
    assert op_names(asked) == ["ASK_USER"] and op_names(resolved) == ["RESOLVE"]
    either = Counter(blueprint(rng, scenario="conflict")["task"] for _ in range(60))
    assert set(either) == {"turn", "consolidate"}
    # Every other name decides the task by itself.
    assert blueprint(rng, scenario="forget")["task"] == "turn"
    assert blueprint(rng, scenario="old_events")["task"] == "consolidate"


# -- every example ----------------------------------------------------------


@pytest.mark.unit
def test_every_id_an_operation_names_is_in_the_memories(mixed):
    seen = Counter()
    for ex in mixed:
        known = set(by_id(ex))
        for op in ex["operations"]:
            seen[op["op"]] += 1
            if "id" in op:
                assert op["id"] in known
            if op["op"] in ("MERGE", "RESOLVE", "SUMMARISE"):
                assert set(op["ids"]) <= known
                assert len(set(op["ids"])) >= 2
            if op["op"] in ("REFINE", "FORGET", "ASK_USER"):
                assert "id" in op
    assert set(seen) == {
        "RETAIN",
        "REFINE",
        "FORGET",
        "ASK_USER",
        "NOOP",
        "MERGE",
        "RESOLVE",
        "SUMMARISE",
    }


@pytest.mark.unit
def test_no_private_bookkeeping_reaches_the_examples(mixed):
    assert not re.search(r'"_\w+":', json.dumps(mixed))
    assert '"ops"' not in json.dumps(mixed) and '"keep"' not in json.dumps(mixed)


# -- held-out vocabulary ----------------------------------------------------


@pytest.mark.unit
def test_the_last_quarter_of_every_list_is_held_out():
    seen, held = pool_for("train"), pool_for("test")
    assert pool_for("validation") == seen
    for name, items in VOCAB.items():
        assert seen[name] + held[name] == items
        assert len(held[name]) == max(1, round(len(items) * 0.25))
    assert held["CITIES"] == ["Tokyo", "Dublin", "Nairobi", "Madrid"]
    assert held["RESTATE_TEMPLATES"] == ["Again, {s}"]
    with pytest.raises(ValueError):
        pool_for("production")


@pytest.mark.unit
@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_a_split_only_uses_its_own_part_of_the_vocabulary(split):
    pool = pool_for(split)
    for ex in draw("noop_smalltalk", "turn", split):
        assert (ex["user"], ex["assistant"]) in pool["SMALL_TALK"]
    for ex in draw("noop_passing", "turn", split):
        assert ex["user"] in pool["PASSING_STATES"]
    for ex in draw("retain_pref", "turn", split):
        assert (ex["user"], ex["operations"][0]["content"]) in pool["STYLE_PREFS"]
    for ex in draw("retain_event", "turn", split):
        assert ex["operations"][0]["content"] in [
            mem for _, mem in pool["TIMED_EVENTS"]
        ]
    lives_in = FACT_KINDS["city"]["mem"].format(v="")
    cities = set()
    for ex in draw("refine", "turn", split, n=120):
        for text in [m["content"] for m in ex["memories"]] + [
            ex["operations"][0]["content"].split(" (previously ")[0]
        ]:
            if text.startswith(lives_in):
                cities.add(text[len(lives_in) :])
    assert cities and cities <= set(pool["CITIES"])
    for ex in draw("old_events", "consolidate", split):
        summary = ex["operations"][0]["content"].rsplit(" (", 1)[0]
        assert summary in [group[-1] for group in pool["EVENT_GROUPS"]]


# -- many examples ----------------------------------------------------------


@pytest.mark.unit
def test_splits_come_out_near_the_requested_shares(mixed):
    assert len(mixed) == 400
    sizes = Counter(ex["split"] for ex in mixed)
    assert abs(sizes["train"] - 328) <= 1
    assert abs(sizes["validation"] - 28) <= 1
    assert abs(sizes["test"] - 44) <= 1
    assert [ex["split"] for ex in mixed] == sorted(
        (ex["split"] for ex in mixed), key=["train", "validation", "test"].index
    )
    turns = sum(ex["task"] == "turn" for ex in mixed) / len(mixed)
    assert 0.70 <= turns <= 0.78  # three in four for training, five in seven for test

    halves = Counter(ex["split"] for ex in blueprints(100, splits=(0.5, 0.0, 0.5)))
    assert halves == {"train": 50, "test": 50}
    assert blueprints(0) == []


@pytest.mark.unit
def test_no_two_examples_share_task_memories_and_message(mixed):
    keys = [json.dumps([ex["task"], ex["memories"], ex["user"]]) for ex in mixed]
    assert len(keys) == len(set(keys))
    # Small talk has few messages, so repeats must have been thrown away.
    talk = blueprints(120, scenarios=["noop_smalltalk"])
    keys = [json.dumps([ex["memories"], ex["user"]]) for ex in talk]
    assert len(talk) == 120 and len(keys) == len(set(keys))


@pytest.mark.unit
def test_scenarios_limits_what_is_drawn():
    only = blueprints(90, seed=1, scenarios=["forget", "duplicate", "noop"])
    assert {(ex["task"], ex["scenario"]) for ex in only} == {
        ("turn", "forget"),
        ("consolidate", "duplicate"),
        ("consolidate", "noop"),
    }
    assert {ex["task"] for ex in blueprints(30, scenarios=["refine", "multi"])} == {
        "turn"
    }
    assert {ex["task"] for ex in blueprints(30, scenarios=["old_events"])} == {
        "consolidate"
    }
    both = blueprints(60, scenarios=["conflict"])
    assert {ex["task"] for ex in both} == {"turn", "consolidate"}


@pytest.mark.unit
def test_every_scenario_turns_up_when_none_is_asked_for():
    rng = random.Random(9)
    drawn = Counter()
    for _ in range(1500):
        ex = blueprint(rng)
        drawn[(ex["task"], ex["scenario"])] += 1
    assert {s for t, s in drawn if t == "turn"} == set(SCENARIOS)
    assert {s for t, s in drawn if t == "consolidate"} == set(CONSOLIDATION_SCENARIOS)
    turns = sum(n for (t, _), n in drawn.items() if t == "turn")
    assert 0.70 <= turns / 1500 <= 0.80
    # The most common turn is an event, as the weights say.
    assert max(SCENARIOS, key=lambda s: drawn[("turn", s)]) == "retain_event"


@pytest.mark.unit
def test_bad_arguments_are_refused():
    rng = random.Random(0)
    with pytest.raises(ValueError):
        blueprint(rng, split="production")
    with pytest.raises(ValueError):
        blueprint(rng, task="tidy")
    with pytest.raises(ValueError):
        blueprint(rng, scenario="retain_everything")
    with pytest.raises(ValueError):
        blueprint(rng, task="consolidate", scenario="forget")
    with pytest.raises(ValueError):
        blueprints(10, scenarios=["retain_everything"])
    with pytest.raises(ValueError):
        blueprints(10, scenarios=[])
    with pytest.raises(ValueError):
        blueprints(10, splits=(0.0, 0.0, 0.0))


def test_a_seed_splits_the_same_on_every_python_version():
    # 0.82 + 0.07 + 0.11 is not 1.0 with a plain sum before Python 3.12, which
    # moved one example of 120 from validation to train.
    from memorizz.finetune.manager_data import _split_counts

    assert _split_counts(120, (0.82, 0.07, 0.11)) == [98, 9, 13]
    assert _split_counts(1810, (0.82, 0.07, 0.11)) == [1484, 127, 199]
    assert sum(_split_counts(7, (0.82, 0.07, 0.11))) == 7
