"""Fine-tuning a memory manager: its dataset, its checks and its scores.

A memory manager dataset holds examples of the two things the manager does.
A turn example is today's date, the memories the model is shown, one turn
and the operations to write; a consolidation example is a list of memories
and the operations that tidy them:

    input {"task": "turn" | "consolidate", "today": "2026-04-20",
           "memories": [{"id": "m1", "type": "semantic", "content": "…"}],
           "user": "…", "assistant": "…"}
    label {"operations": [{"op": "RETAIN", "type": "episodic",
                           "content": "…", "when": "last Saturday"}]}

Examples come from three places. Code writes them from scenarios
(:mod:`manager_data`): the scenario decides the right answer, so the labels
are right by construction. A teacher LLM can then rewrite the user's message
so it reads like something a person typed, and answer the rewritten example
cold: where its operations differ from the scenario's, the rewrite changed
the meaning and the example is dropped. The third source is production: a
logged call a person corrected or confirmed.
"""

from __future__ import annotations

import json
import random
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from .. import memory_manager as mm
from . import manager_data
from .models import Example, ExampleStatus

KIND = "manager"
TASK = "memory_manager"
#: How far a new manager may fall on the fixed test sets and still replace
#: the one in use (two points of ops_exact).
GATE_TOLERANCE = 0.02

REWRITE_SYSTEM = """You rewrite one chat message so it sounds like a real person typed it.
Keep the meaning exactly. Keep every phrase listed in "keep" word for word.
Do not add new facts about the user. Do not add, remove or change any dates or time expressions.
Follow the style. Reply with JSON: {"message": "..."}"""
TRAIN_STYLES = [
    "casual, lower case, no full stop at the end",
    "chatty, with a little small talk around it",
    "short and blunt",
    "polite and slightly formal",
    "typed quickly on a phone",
]
TEST_STYLES = TRAIN_STYLES + [
    "rambling, like a voice note typed out",
    "dry and matter of fact",
]
REWRITE_SHARE = 0.8  # share of turn messages the teacher rewrites
VERIFY_SHARE = 0.3  # share of rewritten training examples the teacher answers

SCENARIO_TITLES = {
    "retain_fact": "A new fact about the user",
    "retain_pref": "A preference or a standing instruction",
    "retain_event": "Something that happened, with a time",
    "retain_two": "Two facts in one message",
    "refine": "A fact that changed",
    "correction": "A correction of a stored fact",
    "conflict": "A message that disagrees with memory",
    "forget": "A request to forget",
    "noop_smalltalk": "Small talk",
    "noop_known": "Something already in memory",
    "noop_hypothetical": "A hypothetical or a plan not made",
    "noop_other_person": "A fact about someone else",
    "noop_passing": "A passing state (tired, hungry)",
    "multi": "Several operations in one turn",
    "noop": "Nothing to tidy",
    "duplicate": "The same fact saved twice",
    "old_events": "Old events to summarise",
    "duplicate+old_events": "A duplicate and old events",
    "conflict+old_events": "A conflict and old events",
    "duplicate+conflict": "A duplicate and a conflict",
}

Progress = Optional[Callable[[int, int, str], None]]


def default_spec() -> Dict[str, Any]:
    return {
        "schema": mm.SCHEMA,
        "layout": mm.LAYOUT,
        "tasks": list(mm.TASKS),
    }


def scenarios() -> List[Dict[str, Any]]:
    """Every scenario code can write, with its share of a generated set."""
    turn = [
        {
            "task": mm.TURN,
            "name": name,
            "title": SCENARIO_TITLES.get(name, name),
            "weight": weight,
        }
        for name, weight in manager_data.SCENARIOS.items()
    ]
    weights = getattr(manager_data, "_CLUTTER", None) or {}
    tidy = [
        {
            "task": mm.CONSOLIDATE,
            "name": name,
            "title": SCENARIO_TITLES.get(name, name),
            "weight": weights.get(name),
        }
        for name in manager_data.CONSOLIDATION_SCENARIOS
    ]
    return turn + tidy


# -- one example -------------------------------------------------------------------


def validate(given: Mapping[str, Any], label: Mapping[str, Any]) -> None:
    """Raise ValueError when an example cannot be trained or scored on."""
    task = given.get("task") or mm.TURN
    if task not in mm.TASKS:
        raise ValueError("input.task must be turn or consolidate")
    try:
        mm._day(given.get("today"))
    except (TypeError, ValueError):
        raise ValueError("input.today must be a date such as 2026-04-20") from None
    if not given.get("today"):
        raise ValueError("input.today must be a date such as 2026-04-20")
    memories = given.get("memories") or []
    if not isinstance(memories, list):
        raise ValueError("input.memories must be a list")
    seen = set()
    for memory in memories:
        if not isinstance(memory, Mapping) or not memory.get("id"):
            raise ValueError("Each memory needs an id, a type and its content")
        if memory.get("type") not in mm.TYPES or not memory.get("content"):
            raise ValueError(
                f"Memory {memory.get('id')} needs a type (semantic, episodic or "
                "procedural) and its content"
            )
        if memory["id"] in seen:
            raise ValueError(f"Two memories are called {memory['id']}")
        seen.add(memory["id"])
    if task == mm.TURN and not str(given.get("user") or "").strip():
        raise ValueError("A turn example needs input.user (what the user wrote)")
    if task == mm.CONSOLIDATE and len(memories) < 1:
        raise ValueError("A consolidation example needs memories to review")
    operations = label.get("operations")
    if not isinstance(operations, list) or not operations:
        raise ValueError(
            'label.operations must list the operations; [{"op": "NOOP"}] for none'
        )
    checked = mm.check_operations(operations, memories, task)
    bad = next((c for c in checked if c.status == "skip"), None)
    if bad is not None:
        raise ValueError(
            f"{json.dumps(bad.op, ensure_ascii=False)} cannot be a label: {bad.reason}"
        )


def text_of(given: Mapping[str, Any]) -> str:
    """What makes an example the same as another (for duplicates): its
    task, the memories shown and, for a turn, the user's message. The same
    message over different memories is another example."""
    memories = json.dumps(
        sorted(str(m.get("content")) for m in given.get("memories") or []),
        ensure_ascii=False,
    )
    if (given.get("task") or mm.TURN) == mm.TURN:
        said = " ".join(str(given.get("user") or "").lower().split())
        return f"turn|{said}|{memories}"
    return f"consolidate|{memories}"


def example_of(row: Mapping[str, Any]) -> Dict[str, Any]:
    """A dataset row as the example the manager is asked and scored on."""
    from .training.manager_lm import example_of as build

    return build(dict(row))


def chat_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    """One example as a prompt/completion pair: what the trainer reads, and
    what TRL, Unsloth or Liquid's own trainers take as it is."""
    example = example_of(row)
    return {
        "prompt": mm.messages_for(example),
        "completion": [
            {"role": "assistant", "content": mm.completion_for(example["operations"])}
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "task": example["task"],
        "scenario": example["scenario"],
    }


def describe() -> Dict[str, str]:
    return {
        "style": (
            "prompt/completion pairs: the task's system prompt, then today's "
            "date with its weekday, the memories under short ids and the turn; "
            "the completion is the operations as JSON. Reasoning is off."
        ),
        "objective": (
            "next-token cross-entropy on the completion only; LoRA, merged "
            "into the model when training ends"
        ),
    }


def label_counts(examples: Iterable[Example]) -> Dict[str, Dict[str, int]]:
    """Examples per scenario and status."""
    counts: Dict[str, Dict[str, int]] = {}
    for example in examples:
        bucket = counts.setdefault(example.case_type or "other", {})
        bucket[example.status] = bucket.get(example.status, 0) + 1
    return dict(sorted(counts.items()))


def operation_counts(examples: Iterable[Example]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for example in examples:
        for op in (example.label or {}).get("operations") or []:
            name = str(op.get("op")) if isinstance(op, Mapping) else "?"
            counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: -item[1]))


# -- writing a dataset ---------------------------------------------------------------


def _as_example(dataset_id: str, blueprint: Mapping[str, Any], group: str) -> Example:
    example = Example(
        dataset_id=dataset_id,
        input={
            "task": blueprint["task"],
            "today": blueprint["today"],
            "memories": [dict(m) for m in blueprint["memories"]],
            "user": blueprint.get("user") or "",
            "assistant": blueprint.get("assistant") or "",
        },
        label={"operations": [dict(op) for op in blueprint["operations"]]},
        status=ExampleStatus.ACCEPTED.value,
        split=blueprint.get("split") or "train",
        source="synthetic",
        group=group,
        case_type=blueprint["scenario"],
    )
    return example


def _keeps(text: Any, keep: Iterable[str]) -> bool:
    return (
        isinstance(text, str)
        and bool(text.strip())
        and all(str(k).lower() in text.lower() for k in keep)
    )


def _rewrite_slots(
    blueprints: List[Dict[str, Any]], rng: random.Random, share: float
) -> List[Tuple[Dict[str, Any], Optional[str], str, List[str]]]:
    """What the teacher rewrites: a share of the turn messages, and in a
    consolidation example the second wording of each duplicated fact (so a
    duplicate is not always the same stock phrase)."""
    slots = []
    for blueprint in blueprints:
        keep = [str(k) for k in blueprint.get("keep_words") or []]
        if blueprint["task"] == mm.TURN:
            if rng.random() < share:
                slots.append((blueprint, None, blueprint["user"], keep))
            continue
        for op in blueprint["operations"]:
            if op.get("op") != "MERGE":
                continue
            memory = next(
                (m for m in blueprint["memories"] if m["id"] == op["ids"][-1]), None
            )
            if memory is None or rng.random() >= share:
                continue
            content = memory["content"]
            slots.append(
                (
                    blueprint,
                    memory["id"],
                    content,
                    [k for k in keep if k.lower() in content.lower()],
                )
            )
    return slots


def rewrite(
    blueprints: List[Dict[str, Any]],
    teacher: Any,
    *,
    seed: int,
    share: float = REWRITE_SHARE,
    progress: Progress = None,
) -> Dict[str, int]:
    """Have the teacher reword messages in place. A rewrite is kept only when
    every phrase the answer depends on is still in it, word for word."""
    rng = random.Random(seed)
    slots = _rewrite_slots(blueprints, rng, share)
    done = rejected = failed = 0
    for index, (blueprint, memory_id, text, keep) in enumerate(slots):
        if progress and index % 5 == 0:
            progress(
                index, len(slots), f"rewriting message {index + 1} of {len(slots)}"
            )
        styles = TRAIN_STYLES if blueprint.get("split") == "train" else TEST_STYLES
        try:
            answer = teacher.ask(
                json.dumps(
                    {"message": text, "keep": keep, "style": rng.choice(styles)},
                    ensure_ascii=False,
                ),
                REWRITE_SYSTEM,
            )
        except Exception:
            failed += 1
            continue
        new = answer.get("message") if isinstance(answer, Mapping) else None
        if not _keeps(new, keep):
            rejected += 1
            continue
        if memory_id is None:
            blueprint["user"] = new.strip()
        else:
            next(m for m in blueprint["memories"] if m["id"] == memory_id)[
                "content"
            ] = new.strip()
        blueprint["rewritten"] = True
        done += 1
    return {
        "asked": len(slots),
        "rewritten": done,
        "rejected": rejected,
        "failed": failed,
    }


def check_labels(
    blueprints: List[Dict[str, Any]],
    teacher: Any,
    *,
    seed: int,
    share: float = VERIFY_SHARE,
    progress: Progress = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Have the teacher answer rewritten examples as the model will be asked
    (the same system prompt and prompt) and drop those where its operations
    differ from the scenario's: the rewrite changed the meaning. A share of
    the training examples is checked and every held-out one, because a wrong
    label in a test set distorts every score that follows."""
    rng = random.Random(seed)
    chosen = [
        b
        for b in blueprints
        if b.get("rewritten") and (b.get("split") != "train" or rng.random() < share)
    ]
    dropped: List[int] = []
    by_scenario: Dict[str, List[int]] = {}
    for index, blueprint in enumerate(chosen):
        if progress and index % 5 == 0:
            progress(index, len(chosen), f"checking label {index + 1} of {len(chosen)}")
        system, prompt = (m["content"] for m in mm.messages_for(blueprint))
        try:
            answer = teacher.ask(prompt, system)
        except Exception:
            answer = None
        operations = answer.get("operations") if isinstance(answer, Mapping) else None
        agreed = isinstance(operations, list) and mm.same_ops(
            operations, blueprint["operations"]
        )
        blueprint["verified"] = bool(agreed)
        by_scenario.setdefault(blueprint["scenario"], []).append(int(agreed))
        if not agreed:
            dropped.append(id(blueprint))
    kept = [b for b in blueprints if id(b) not in dropped]
    return kept, {
        "checked": len(chosen),
        "agreed": len(chosen) - len(dropped),
        "agreement": round(1 - len(dropped) / len(chosen), 4) if chosen else None,
        "dropped": len(dropped),
        "by_scenario": {
            name: {"checked": len(hits), "agreed": sum(hits)}
            for name, hits in sorted(by_scenario.items())
        },
    }


def build(
    dataset_id: str,
    *,
    count: int,
    seed: int = 3407,
    only: Optional[List[str]] = None,
    teacher: Any = None,
    verify: bool = True,
    existing: Iterable[str] = (),
    progress: Progress = None,
) -> Tuple[List[Example], Dict[str, Any]]:
    """Write ``count`` examples. ``only`` names the scenarios to write
    (default: all, in their usual shares). With a ``teacher`` the messages
    are rewritten and, with ``verify``, the rewritten ones are checked."""
    known = {s["name"] for s in scenarios()}
    unknown = [name for name in only or [] if name not in known]
    if unknown:
        raise ValueError(f"Not scenarios of a memory manager: {', '.join(unknown)}")
    if progress:
        progress(0, 1, f"writing {count} examples from scenarios")
    blueprints = manager_data.blueprints(count, seed=seed, scenarios=only or None)
    report: Dict[str, Any] = {"written": len(blueprints), "seed": seed}
    if teacher is not None:
        report["rewrite"] = rewrite(
            blueprints, teacher, seed=seed + 11, progress=progress
        )
        if verify:
            blueprints, report["label_check"] = check_labels(
                blueprints, teacher, seed=seed + 21, progress=progress
            )
    seen = set(existing)
    examples: List[Example] = []
    duplicates = 0
    for index, blueprint in enumerate(blueprints):
        example = _as_example(dataset_id, blueprint, f"gen-{seed}-{index}")
        key = text_of(example.input)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        if blueprint.get("rewritten"):
            example.meta = {**(example.meta or {}), "rewritten": True}
            example.verified = blueprint.get("verified")
        examples.append(example)
    report["duplicates"] = duplicates
    report["scenarios"] = {
        name: sum(1 for e in examples if e.case_type == name)
        for name in sorted({e.case_type for e in examples})
    }
    report["splits"] = {
        split: sum(1 for e in examples if e.split == split)
        for split in ("train", "validation", "test")
    }
    return examples, report


def from_calls(
    dataset_id: str,
    records: Iterable[Mapping[str, Any]],
    *,
    held_back: float = 0.25,
    seed: int = 7,
) -> Tuple[List[Example], int]:
    """Logged calls a person corrected or confirmed, as examples. A share is
    held back (test split): a new manager must do better on turns it was
    not trained on before it replaces the one in use."""
    examples: List[Example] = []
    skipped = 0
    for record in records:
        made = mm.ManagerLog.as_example(record)
        if made is None:
            continue
        try:
            validate(made["input"], made["label"])
        except ValueError:
            skipped += 1
            continue
        call_id = str(made.get("call_id") or "")
        rng = random.Random(f"{seed}:{call_id}")
        examples.append(
            Example(
                dataset_id=dataset_id,
                input=made["input"],
                label=made["label"],
                status=ExampleStatus.ACCEPTED.value,
                split="test" if rng.random() < held_back else "train",
                source="production",
                group=f"call-{call_id}",
                case_type="production",
                meta={"call_id": call_id},
            )
        )
    return examples, skipped


# -- scoring -------------------------------------------------------------------------


def score_model(
    model: str,
    rows: List[Mapping[str, Any]],
    *,
    max_length: int = 2048,
    batch_size: int = 8,
    progress: Progress = None,
) -> Dict[str, Any]:
    """The scores of a model folder (or a base model's id) on ``rows``."""
    import os

    from .training import manager_lm

    examples = [example_of(row) for row in rows]
    folder = os.path.isdir(str(model))
    # A folder an agent already loaded is scored on that copy and left
    # loaded. One loaded only for this score is freed after it, so a
    # comparison of three models holds one at a time (3.5 GB each).
    loaded_before = str(model) in mm._LOCAL
    if folder:
        tokenizer, lm, device = mm._load_local(str(model))
        lock = mm._GENERATE_LOCKS[str(model)]
    else:
        from .training.common import pick_device

        device = pick_device(None)
        tokenizer, lm = manager_lm.load(str(model), device)
        lm.eval()
        lock = None
    manifest = mm.ManagerManifest.load(model) if folder else mm.ManagerManifest()

    class _Report:
        def check(self) -> None:
            return None

        def status(self, message: str, **extra: Any) -> None:
            if progress:
                progress(0, 1, message)

    def run(tokenizer: Any, lm: Any) -> Dict[str, Any]:
        return manager_lm.evaluate_examples(
            tokenizer,
            lm,
            device,
            examples,
            manifest,
            batch_size=batch_size,
            max_length=max_length,
            report=_Report(),
            label="Scoring",
        )

    try:
        if lock is not None:
            with lock:
                return run(tokenizer, lm)
        return run(tokenizer, lm)
    finally:
        del lm, tokenizer
        if folder and not loaded_before:
            mm.unload_local(str(model))
        if not folder or not loaded_before:
            _free(device)


def _free(device: str) -> None:
    import gc

    gc.collect()
    try:
        import torch

        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        pass


def gate(
    candidate: Mapping[Tuple[str, str], Mapping[str, Any]],
    in_use: Mapping[Tuple[str, str], Mapping[str, Any]],
    recent: Iterable[str],
    *,
    tolerance: float = GATE_TOLERANCE,
) -> Dict[str, Any]:
    """May a new manager replace the one in use?

    ``candidate`` and ``in_use`` map ``(dataset id, split)`` to a recorded
    evaluation. On every held-out set both were scored on, the new one must
    be no worse than ``tolerance`` below the old on a fixed set, and at
    least as good on a set of recent production turns (``recent``: those
    datasets' ids). With no shared set there is nothing to judge by."""
    recent = set(recent)
    checks = []
    for key in sorted(set(candidate) & set(in_use)):
        new = candidate[key]["metrics"].get("ops_exact")
        old = in_use[key]["metrics"].get("ops_exact")
        if new is None or old is None:
            continue
        is_recent = key[0] in recent
        floor = old if is_recent else old - tolerance
        checks.append(
            {
                "dataset_id": key[0],
                "dataset_name": candidate[key].get("dataset_name"),
                "split": key[1],
                "kind": "recent turns" if is_recent else "fixed set",
                "count": candidate[key].get("count"),
                "new": new,
                "in_use": old,
                "needs": round(floor, 4),
                "passed": new >= floor - 1e-9,
            }
        )
    if not checks:
        return {
            "status": "unknown",
            "passed": False,
            "checks": [],
            "reason": (
                "The two managers have not been scored on the same held-out "
                "examples yet: score both first."
            ),
        }
    failed = [c for c in checks if not c["passed"]]
    return {
        "status": "failed" if failed else "passed",
        "passed": not failed,
        "checks": checks,
        "reason": (
            "; ".join(
                f"{c['new']:.1%} on {c['dataset_name']} ({c['kind']}), "
                f"needs {c['needs']:.1%}"
                for c in failed
            )
            if failed
            else "No worse on every fixed set and at least as good on recent turns."
        ),
    }


__all__ = [
    "GATE_TOLERANCE",
    "KIND",
    "REWRITE_SHARE",
    "REWRITE_SYSTEM",
    "TASK",
    "VERIFY_SHARE",
    "build",
    "chat_row",
    "check_labels",
    "default_spec",
    "describe",
    "example_of",
    "from_calls",
    "gate",
    "label_counts",
    "operation_counts",
    "rewrite",
    "scenarios",
    "score_model",
    "text_of",
    "validate",
]
