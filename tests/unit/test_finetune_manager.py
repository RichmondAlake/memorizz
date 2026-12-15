"""Fine-tuning a memory manager: its dataset (scenarios, a teacher's rewrite
and label check, logged calls), its export, its scores and the gate a new
version passes before it replaces the one in use. No model is downloaded:
stand-ins play the teacher and the scores are recorded by hand."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memorizz import memory_manager as mm
from memorizz.finetune import FineTuning, FineTuningError
from memorizz.finetune import manager as ftm
from memorizz.finetune.bases import default_base, resolve_base
from memorizz.finetune.models import TrainingRun
from memorizz.finetune.training import manager_lm
from memorizz.finetune.worker import trainer_for
from memorizz.memory_provider import FileSystemConfig, FileSystemProvider

pytestmark = pytest.mark.unit


@pytest.fixture
def ft(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path / "home"))
    provider = FileSystemProvider(
        FileSystemConfig(root_path=str(tmp_path / "mem"), lazy_vector_indexes=True)
    )
    return FineTuning(provider, home=str(tmp_path / "home" / "finetune"))


def _dataset(ft, **kwargs):
    return ft.create_dataset("manager", "memory_manager", **kwargs)


class _Teacher:
    """Rewrites a message by adding small talk (keeping it whole), and
    answers a label check with ``answer(prompt)``."""

    model = "teacher"

    def __init__(self, answer=None, rewrite=None):
        self.answer = answer
        self.rewrite = rewrite or (lambda message: f"hey so {message} lol")
        self.rewrites = 0
        self.checks = 0

    def generate_text(self, prompt, instructions=None, **kwargs):
        if instructions == ftm.REWRITE_SYSTEM:
            self.rewrites += 1
            given = json.loads(prompt)
            return json.dumps({"message": self.rewrite(given["message"])})
        self.checks += 1
        return json.dumps({"operations": self.answer(prompt)})

    def get_config(self):
        return {"provider": "openai", "model": "teacher"}

    def get_last_usage(self):
        return None


def _run(ft, tmp_path, dataset, score, n=20, weights=True):
    right = round(score * n)
    run = TrainingRun(
        dataset_id=dataset.dataset_id,
        kind="manager",
        task="memory_manager",
        base_model="LiquidAI/LFM3-1.7B",
        backbone="lm",
        status="succeeded",
        metrics_before={"ops_exact": 0.1, "count": n},
        metrics_after={
            "ops_exact": score,
            "count": n,
            "per_item": {f"x{i}": 1.0 if i < right else 0.0 for i in range(n)},
        },
    )
    run.output_dir = str(tmp_path / "runs" / run.run_id)
    model = Path(run.output_dir) / "model"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    if weights:
        (model / "model.safetensors").write_bytes(b"0")
    run.progress = {"model_dir": str(model)}
    ft.store.save_run(run)
    return run


def _score(ft, dataset, run, value, split="test", count=20):
    ft.store.save_eval(
        {
            "eval_id": f"fteval-{run.run_id}-{dataset.dataset_id}-{split}",
            "dataset_id": dataset.dataset_id,
            "dataset_name": dataset.name,
            "split": split,
            "count": count,
            "model": {"type": "run", "run_id": run.run_id, "label": run.run_id},
            "metrics": {"ops_exact": value},
            "created_at": f"2026-12-14T10:00:{len(ft.store.list_evals()):02d}",
        }
    )


# -- the kind ------------------------------------------------------------------


def test_the_manager_kind_is_a_task_with_its_own_base_and_trainer():
    task = next(t for t in FineTuning.tasks() if t["kind"] == "manager")
    assert task["task"] == "memory_manager"
    assert task["metrics"][0] == "ops_exact"
    assert set(task["metrics"]) == set(mm.METRICS)
    assert task["spec"]["schema"] == mm.SCHEMA
    base = default_base("manager")
    assert base.model_id == "LiquidAI/LFM3-1.7B" and base.backbone == "lm"
    assert resolve_base("/models/my-lfm3-manager", "manager").family == "lfm3"
    assert resolve_base("org/other-small-lm", "manager").backbone == "lm"
    config = {"kind": "manager", "backbone": "lm", "backend": "local"}
    assert trainer_for(config) is manager_lm.train
    assert FineTuning._primary_metric("manager", "memory_manager") == "ops_exact"


def test_lora_goes_on_lfm3s_own_layers():
    class _Model:
        def __init__(self, names):
            self.names = names

        def named_modules(self):
            return [(name, None) for name in self.names]

    lfm = _Model(["layers.0.q_proj", "layers.0.w1", "layers.0.in_proj", "head"])
    assert manager_lm.lora_targets(lfm, "lfm3") == ["q_proj", "in_proj", "w1"]
    assert manager_lm.lora_targets(lfm, "qwen3") == "all-linear"
    assert manager_lm.lora_targets(lfm, "lfm3", "q_proj, head") == ["q_proj", "head"]
    assert manager_lm.lora_targets(_Model(["dense"]), "lfm3") == "all-linear"
    assert (
        manager_lm.DEFAULTS["lora_r"] == 16 and manager_lm.DEFAULTS["lora_alpha"] == 32
    )
    assert manager_lm.DEFAULTS["lora_dropout"] == 0.05
    assert len(manager_lm.LFM3_TARGETS) == 9


def test_training_text_masks_everything_but_the_reply():
    class _Tokenizer:
        eos_token = "<eos>"

        def apply_chat_template(self, messages, **kwargs):
            text = "".join(f"<{m['role']}>{m['content']}<end>" for m in messages)
            assert kwargs.get("enable_thinking") is False
            return text + ("<assistant>" if kwargs["add_generation_prompt"] else "")

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

    example = {
        "task": "turn",
        "today": "2026-04-20",
        "memories": [],
        "user": "I live in Leeds",
        "assistant": "",
        "operations": [
            {"op": "RETAIN", "type": "semantic", "content": "Lives in Leeds"}
        ],
    }
    tokenizer = _Tokenizer()
    prompt, completion = manager_lm.pair_text(tokenizer, example, mm.ManagerManifest())
    assert prompt.endswith("<assistant>")
    assert completion == mm.completion_for(example["operations"]) + "<end>"
    ((ids, labels),) = manager_lm.encode(tokenizer, [(prompt, completion)], 10_000)
    assert len(ids) == len(labels) == len(prompt) + len(completion)
    assert set(labels[: len(prompt)]) == {-100}
    assert labels[len(prompt) :] == ids[len(prompt) :]
    # A pair that does not fit is left out: cutting it would cut the reply.
    assert manager_lm.encode(tokenizer, [(prompt, completion)], 50) == []


# -- the dataset ---------------------------------------------------------------


def test_code_writes_accepted_examples_in_three_splits(ft):
    dataset = _dataset(ft)
    report = ft.generate(dataset.dataset_id, count=120)
    assert report["added"] == 120 and "teacher" not in report
    assert report["splits"] == {"train": 98, "validation": 9, "test": 13}
    info = ft.dataset(dataset.dataset_id)
    assert info["counts"]["status"] == {"accepted": 120}
    assert "retain_event" in info["labels"] and "duplicate" in info["labels"]
    rows = ft.store.examples(dataset.dataset_id)
    assert {e.input["task"] for e in rows} == {"turn", "consolidate"}
    for example in rows:
        ftm.validate(example.input, example.label)
    # A second batch adds new examples, not the same ones again.
    again = ft.generate(dataset.dataset_id, count=60)
    assert again["added"] + again["duplicates"] == 60 and again["added"] > 50
    texts = [ft._example_text(e) for e in ft.store.examples(dataset.dataset_id)]
    assert len(texts) == len(set(texts))


def test_scenarios_can_be_chosen(ft):
    dataset = _dataset(ft)
    report = ft.generate(
        dataset.dataset_id, count=30, scenarios=["forget", "noop_other_person"]
    )
    assert set(report["scenarios"]) == {"forget", "noop_other_person"}
    with pytest.raises(FineTuningError, match="Not scenarios"):
        ft.generate(dataset.dataset_id, count=5, scenarios=["nonsense"])
    names = {s["name"] for s in ft.manager_scenarios()}
    assert {"retain_event", "old_events", "duplicate+conflict"} <= names
    assert all(s["title"] != s["name"] for s in ft.manager_scenarios())


def test_a_teacher_rewrites_messages_and_wrong_rewrites_are_dropped(ft):
    dataset = _dataset(ft)

    def cold(prompt):
        # The teacher answers as the model would be asked; it calls every
        # "forget" turn a NOOP, so those rewrites are judged to have drifted.
        return [{"op": "NOOP"}]

    teacher = _Teacher(answer=cold)
    report = ft.generate(
        dataset.dataset_id,
        count=80,
        scenarios=["forget", "noop_smalltalk"],
        rewrite=True,
        teacher_model=teacher,
    )
    assert report["rewrite"]["rewritten"] == teacher.rewrites > 30
    check = report["label_check"]
    assert check["checked"] == teacher.checks
    assert check["by_scenario"]["noop_smalltalk"]["agreed"] == (
        check["by_scenario"]["noop_smalltalk"]["checked"]
    )
    assert check["by_scenario"]["forget"]["agreed"] == 0
    assert check["dropped"] == check["by_scenario"]["forget"]["checked"] > 0
    assert report["added"] == 80 - check["dropped"] - report["duplicates"]
    rows = ft.store.examples(dataset.dataset_id)
    rewritten = [e for e in rows if e.meta.get("rewritten")]
    assert rewritten and all(e.input["user"].startswith("hey so ") for e in rewritten)
    # Every rewritten held-out example was checked; a share of training ones.
    held_out = [e for e in rewritten if e.split != "train"]
    assert held_out and all(e.verified is True for e in held_out)
    assert any(e.verified is None for e in rewritten if e.split == "train")
    assert report["teacher"] and report["usage"]["calls"] == (
        teacher.rewrites + teacher.checks
    )


def test_a_rewrite_that_loses_the_users_words_is_not_used(ft):
    dataset = _dataset(ft)
    teacher = _Teacher(rewrite=lambda message: "something else entirely")
    report = ft.generate(
        dataset.dataset_id,
        count=40,
        scenarios=["retain_event"],
        rewrite=True,
        verify=False,
        teacher_model=teacher,
    )
    assert report["rewrite"]["rejected"] > 20
    # Only a message with no phrase the answer depends on could be replaced
    # (the label check is what catches those).
    rows = ft.store.examples(dataset.dataset_id)
    replaced = [e for e in rows if e.meta.get("rewritten")]
    assert len(replaced) == report["rewrite"]["rewritten"] < 6
    assert all(e.label["operations"][0].get("when") is None for e in replaced)


def test_an_example_added_by_hand_is_checked(ft):
    dataset = _dataset(ft)
    good = {
        "task": "turn",
        "today": "2026-04-20",
        "memories": [{"id": "m1", "type": "semantic", "content": "Lives in Leeds"}],
        "user": "Actually I moved to York",
        "assistant": "",
    }
    example = ft.add_example(
        dataset.dataset_id,
        input=good,
        label={
            "operations": [
                {
                    "op": "REFINE",
                    "id": "m1",
                    "type": "semantic",
                    "content": "Lives in York (previously Leeds)",
                }
            ]
        },
    )
    assert example.case_type == "by hand"
    for bad_input, bad_label, message in [
        (
            good,
            {"operations": [{"op": "FORGET", "id": "m9", "reason": "x"}]},
            "unknown memory id m9",
        ),
        (good, {"operations": []}, "label.operations"),
        (
            good,
            {
                "operations": [
                    {
                        "op": "MERGE",
                        "ids": ["m1", "m2"],
                        "type": "semantic",
                        "content": "x",
                    }
                ]
            },
            "not a turn operation",
        ),
        ({**good, "user": ""}, {"operations": [{"op": "NOOP"}]}, "input.user"),
        ({**good, "today": "soon"}, {"operations": [{"op": "NOOP"}]}, "input.today"),
        (
            {**good, "memories": [{"id": "m1", "type": "fact", "content": "x"}]},
            {"operations": [{"op": "NOOP"}]},
            "needs a type",
        ),
    ]:
        with pytest.raises(FineTuningError, match=message):
            ft.add_example(dataset.dataset_id, input=bad_input, label=bad_label)
    with pytest.raises(FineTuningError, match="turns, not stored memories"):
        ft.import_memories(dataset.dataset_id)


def test_the_export_is_prompt_completion_pairs_with_reasoning_off(ft):
    dataset = _dataset(ft)
    ft.generate(dataset.dataset_id, count=20)
    preview = ft.preview(dataset.dataset_id)
    assert preview["format"] == "chat" and "Reasoning is off" in preview["how"]["style"]
    row = preview["rows"][0]
    assert [m["role"] for m in row["prompt"]] == ["system", "user"]
    assert row["prompt"][0]["content"] in (mm.TURN_SYSTEM, mm.CONSOLIDATE_SYSTEM)
    assert "<today>" in row["prompt"][1]["content"]
    assert row["chat_template_kwargs"] == {"enable_thinking": False}
    assert "operations" in json.loads(row["completion"][0]["content"])
    lines = ft.export(dataset.dataset_id, fmt="chat").strip().splitlines()
    assert len(lines) == 20 and json.loads(lines[0])["split"] in (
        "train",
        "validation",
        "test",
    )
    with pytest.raises(ValueError, match="memorizz or chat"):
        ft.export(dataset.dataset_id, fmt="jevembed")


def test_a_run_snapshot_holds_examples_out(ft):
    dataset = _dataset(ft)
    ft.generate(dataset.dataset_id, count=100)
    data = ft._snapshot(ft._dataset(dataset.dataset_id))
    assert len(data["train"]) == 82 and data["test"] and data["validation"]
    example = ftm.example_of(data["test"][0])
    assert example["example_id"] and example["scenario"]
    assert example["operations"] == data["test"][0]["label"]["operations"]


# -- the learning loop ---------------------------------------------------------


def _log_call(ft, user, operations, **extra):
    return mm.ManagerLog(ft.provider).record_call(
        "agent-1",
        {
            "task": "turn",
            "today": "2026-04-20",
            "memories": [],
            "user": user,
            "assistant": "ok",
            "raw": json.dumps({"operations": operations}),
            "operations": [{"op": op, "status": "applied"} for op in operations],
            "valid": True,
            **extra,
        },
    )


def test_labelled_calls_become_examples_once(ft):
    dataset = _dataset(ft)
    wrong = [
        {"op": "RETAIN", "type": "episodic", "content": "Ran a marathon", "when": None}
    ]
    right = [
        {
            "op": "RETAIN",
            "type": "episodic",
            "content": "Signed up for a marathon",
            "when": None,
        }
    ]
    first = _log_call(ft, "I signed up for a marathon", wrong)
    second = _log_call(
        ft,
        "I live in Leeds",
        [{"op": "RETAIN", "type": "semantic", "content": "Lives in Leeds"}],
    )
    _log_call(ft, "nice weather", [{"op": "NOOP"}], fallback=True)
    listed = ft.manager_calls()
    assert listed["totals"] == {
        "calls": 3,
        "labelled": 0,
        "skipped": 0,
        "fallback": 1,
        "in_a_dataset": 0,
    }
    assert ft.manager_calls(only="fallback")["total"] == 1
    assert ft.import_manager_calls(dataset.dataset_id)["added"] == 0

    ft.manager_label_call(
        first["call_id"], operations=right, by="me", note="not run yet"
    )
    ft.manager_label_call(second["call_id"])  # right as it stood
    with pytest.raises(FineTuningError, match="Not a valid operation"):
        ft.manager_label_call(first["call_id"], operations=[{"op": "RETAIN"}])
    with pytest.raises(FineTuningError, match="No memory manager call"):
        ft.manager_label_call("mc_missing")
    assert ft.manager_calls(only="labelled")["total"] == 2

    report = ft.import_manager_calls(dataset.dataset_id)
    assert report["added"] == 2 and report["skipped"] == 0
    rows = {e.input["user"]: e for e in ft.store.examples(dataset.dataset_id)}
    assert rows["I signed up for a marathon"].label == {"operations": right}
    assert rows["I live in Leeds"].label["operations"][0]["content"] == "Lives in Leeds"
    assert all(
        e.source == "production" and e.case_type == "production" for e in rows.values()
    )
    assert ft.import_manager_calls(dataset.dataset_id)["added"] == 0
    assert ft.manager_calls()["totals"]["in_a_dataset"] == 2


def test_the_gate_reads_fixed_sets_and_recent_turns():
    def evals(**scores):
        return {
            (name, "test"): {
                "metrics": {"ops_exact": value},
                "dataset_name": name,
                "count": 20,
            }
            for name, value in scores.items()
        }

    old = evals(fixed=0.90, recent=0.50)
    assert ftm.gate(evals(fixed=0.89, recent=0.50), old, {"recent"})["passed"]
    worse_fixed = ftm.gate(evals(fixed=0.87, recent=0.70), old, {"recent"})
    assert not worse_fixed["passed"] and "fixed set" in worse_fixed["reason"]
    worse_recent = ftm.gate(evals(fixed=0.95, recent=0.45), old, {"recent"})
    assert not worse_recent["passed"] and "recent turns" in worse_recent["reason"]
    unknown = ftm.gate(evals(other=0.99), old, {"recent"})
    assert unknown["status"] == "unknown" and not unknown["passed"]


def test_a_manager_is_swapped_in_only_through_the_gate(ft, tmp_path):
    fixed = _dataset(ft, name="Scenarios")
    recent = _dataset(ft, name="Production")
    call = _log_call(
        ft,
        "I live in Leeds",
        [{"op": "RETAIN", "type": "semantic", "content": "Lives in Leeds"}],
    )
    ft.manager_label_call(call["call_id"])
    ft.import_manager_calls(recent.dataset_id)

    v1 = _run(ft, tmp_path, fixed, 0.80)
    with pytest.raises(FineTuningError, match="checks the scores first"):
        ft.activate(v1.run_id, "memory_manager")
    # Nothing is in use: the first manager goes in.
    assert ft.manager_gate(v1.run_id)["passed"]
    assert ft.swap("memory_manager", v1.run_id)["swapped"] == "memory_manager"
    assert mm.active_run(ft.provider) == v1.run_id
    assert mm.active_record(ft.provider)["model_dir"] == v1.progress["model_dir"]
    card = next(c for c in ft.overview() if c["use"] == "memory_manager")
    assert card["in_use"]["run_id"] == v1.run_id and card["candidate"]["in_use"]
    assert card["candidate"]["evidence"]["metric"] == "ops_exact"

    v2 = _run(ft, tmp_path, fixed, 0.90)
    # Not scored on the same examples yet: no evidence, no swap.
    assert ft.manager_gate(v2.run_id)["status"] == "unknown"
    with pytest.raises(FineTuningError, match="has not earned the swap"):
        ft.swap("memory_manager", v2.run_id)
    _score(ft, fixed, v1, 0.80)
    _score(ft, fixed, v2, 0.90)
    _score(ft, recent, v1, 0.60)
    _score(ft, recent, v2, 0.40)
    verdict = ft.manager_gate(v2.run_id)
    assert verdict["status"] == "failed" and verdict["in_use"] == v1.run_id
    assert [c["kind"] for c in verdict["checks"] if not c["passed"]] == ["recent turns"]
    with pytest.raises(FineTuningError, match="recent turns"):
        ft.swap("memory_manager", v2.run_id)
    # A person who has read the scores can still put it in.
    assert (
        ft.swap("memory_manager", v2.run_id, force=True)["gate"]["status"] == "failed"
    )
    assert mm.active_run(ft.provider) == v2.run_id
    ft.swap_back("memory_manager")
    assert mm.active_run(ft.provider) is None

    ft.swap("memory_manager", v1.run_id)
    _score(ft, recent, v2, 0.70)
    assert ft.manager_gate(v2.run_id)["passed"]
    ft.swap("memory_manager", v2.run_id)
    assert mm.active_run(ft.provider) == v2.run_id
    registry = ft.registry()
    job = next(j for j in registry["jobs"] if j["key"] == "memory_manager")
    assert [v["run_id"] for v in job["versions"]] == [v2.run_id, v1.run_id]
    assert "LiquidAI/LFM3-1.7B" in [b["model_id"] for b in job["bases"]]
    assert ft.verdict(v2.run_id)["card"] == "memory_manager"


def test_a_run_without_weights_is_not_swapped_in(ft, tmp_path):
    dataset = _dataset(ft)
    run = _run(ft, tmp_path, dataset, 0.8, weights=False)
    with pytest.raises(FineTuningError, match="no weights"):
        ft.swap("memory_manager", run.run_id)


def test_an_agent_set_to_finetuned_follows_the_manager_in_use(ft, tmp_path):
    dataset = _dataset(ft)
    config = mm.MemoryManagerConfig.from_value("finetuned")
    with pytest.raises(RuntimeError, match="No fine-tuned memory manager is in use"):
        mm.MemoryManager(config, provider=ft.provider)
    v1 = _run(ft, tmp_path, dataset, 0.8)
    ft.swap("memory_manager", v1.run_id)
    mm._MANAGERS.clear()
    first = mm.manager_for(config, ft.provider)
    assert first._folder == v1.progress["model_dir"] and first.problem is None
    v2 = _run(ft, tmp_path, dataset, 0.9)
    ft.swap("memory_manager", v2.run_id, force=True)
    # The next turn picks up the new one without a restart.
    assert mm.manager_for(config, ft.provider)._folder == v2.progress["model_dir"]
    assert mm.manager_for(config, ft.provider) is not first


def test_try_it_shows_what_would_be_applied_and_each_date(ft):
    def model(system, prompt):
        return json.dumps(
            {
                "operations": [
                    {
                        "op": "RETAIN",
                        "type": "episodic",
                        "content": "Ran a half marathon",
                        "when": "last Saturday",
                    },
                    {"op": "FORGET", "id": "m9", "reason": "asked"},
                ]
            }
        )

    reply = ft.manager_try(
        model=model, user="I ran a half marathon last Saturday", today="2026-04-20"
    )
    first, second = reply["operations"]
    assert first["status"] == "apply" and first["date"] == "2026-04-18"
    assert second["status"] == "skip" and second["reason"] == "unknown memory id m9"
    with pytest.raises(FineTuningError, match="Write what the user said"):
        ft.manager_try(model=model, user=" ")
    with pytest.raises(FineTuningError, match="No fine-tuned memory manager is in use"):
        ft.manager_try(user="hello")
    tidy = ft.manager_try(
        model=lambda s, p: '{"operations": [{"op": "NOOP"}]}',
        task="consolidate",
        memories=[
            {
                "id": "m1",
                "type": "semantic",
                "content": "Lives in Leeds",
                "recorded": "2026-01-01",
                "event_date": None,
            }
        ],
    )
    assert tidy["task"] == "consolidate" and tidy["operations"][0]["status"] == "noop"


# -- the trainer on a small machine --------------------------------------------


def test_a_laptop_trains_in_small_batches_with_checkpointing():
    gpu = manager_lm.defaults_for("cuda")
    laptop = manager_lm.defaults_for("mps")
    assert (gpu["batch_size"], gpu["grad_accumulation"]) == (4, 4)
    assert gpu["gradient_checkpointing"] is False
    assert (laptop["batch_size"], laptop["grad_accumulation"]) == (2, 8)
    assert laptop["gradient_checkpointing"] is True
    # The same 16 examples per update, and the notebook's other settings.
    assert laptop["learning_rate"] == gpu["learning_rate"] == 2e-4
    assert manager_lm.defaults_for(None)["gradient_checkpointing"] is True


def test_batches_hold_examples_of_similar_length():
    import random

    rows = [([0] * n, [0] * n) for n in (5, 90, 7, 88, 6, 91, 8, 89)]
    batches = manager_lm.length_batches(rows, 4, random.Random(1))
    assert sorted(len(batch) for batch in batches) == [4, 4]
    assert sorted(sorted(len(ids) for ids, _ in batch) for batch in batches) == [
        [5, 6, 7, 8],
        [88, 89, 90, 91],
    ]
    # Every example is in exactly one batch.
    assert sorted(len(ids) for batch in batches for ids, _ in batch) == sorted(
        len(ids) for ids, _ in rows
    )


def test_the_loss_on_reply_positions_is_the_models_own_loss():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=64, n_positions=32, n_embd=16, n_layer=1, n_head=2
        )
    ).eval()
    input_ids = torch.randint(0, 64, (2, 12))
    attention = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :8] = -100  # the prompt
    labels[1, 10:] = -100  # padding
    own = model(input_ids=input_ids, attention_mask=attention, labels=labels).loss
    fast = manager_lm.completion_loss(model, input_ids, attention, labels)
    assert float(fast) == pytest.approx(float(own), rel=1e-5)
    chosen, how = manager_lm.pick_loss(model, input_ids, attention, labels)
    assert chosen is manager_lm.completion_loss and "reply" in how


def test_a_model_loads_after_another_registered_its_own_config(tmp_path):
    """Liquid's d1 registers the config class it ships for "lfm3"; the Auto
    classes then build transformers' model from it and fail. Stood in for
    here with GPT-2, so nothing is downloaded."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from memorizz.finetune.bases import load_causal_lm

    folder = str(tmp_path / "tiny")
    transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=64, n_positions=32, n_embd=16, n_layer=1, n_head=2
        )
    ).save_pretrained(folder)

    base = type(transformers.GPT2Config()).__mro__[1]

    class Vendored(base):  # another package's idea of a gpt2 config
        model_type = "gpt2"

    AutoConfig.register("gpt2", Vendored, exist_ok=True)
    try:
        assert type(AutoConfig.from_pretrained(folder)) is Vendored
        with pytest.raises(Exception):
            AutoModelForCausalLM.from_pretrained(folder)
        model = load_causal_lm(folder)
        assert type(model) is transformers.GPT2LMHeadModel
        assert type(model.config) is transformers.GPT2Config
    finally:
        CONFIG_MAPPING._extra_content.pop("gpt2", None)
    assert type(AutoConfig.from_pretrained(folder)) is transformers.GPT2Config


def test_the_mcp_tools_build_a_manager_dataset(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from memorizz.approval import SQLiteApprovalStore
    from memorizz.mcp_server.auth import RequestIdentity
    from memorizz.mcp_server.config import (
        EXECUTE_SCOPE,
        READ_SCOPE,
        WRITE_SCOPE,
        MemorizzMCPServerConfig,
    )
    from memorizz.mcp_server.finetune_tools import FineTuneTools
    from memorizz.mcp_server.runtime import MemorizzRuntime
    from memorizz.memory_provider import FileSystemConfig, FileSystemProvider

    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path / "home"))
    provider = FileSystemProvider(
        FileSystemConfig(root_path=tmp_path / "mem", lazy_vector_indexes=True)
    )
    runtime = MemorizzRuntime(
        MemorizzMCPServerConfig(),
        provider=provider,
        approval_store=SQLiteApprovalStore(tmp_path / "a.sqlite3"),
    )
    tools = FineTuneTools(runtime)
    me = RequestIdentity(
        principal=None,
        scopes=frozenset({READ_SCOPE, WRITE_SCOPE, EXECUTE_SCOPE}),
        authenticated=True,
    )
    dataset = tools.create_dataset(
        me, kind="manager", task="memory_manager", name="From MCP"
    )["dataset"]
    report = tools.generate(
        dataset["dataset_id"], me, count=12, scenarios=["noop_other_person", "refine"]
    )["report"]
    assert report["added"] == 12
    found = tools.get_dataset(dataset["dataset_id"], me, limit=50)
    assert {e["case_type"] for e in found["examples"]} == {
        "noop_other_person",
        "refine",
    }
    assert all("operations" in e["label"] for e in found["examples"])
