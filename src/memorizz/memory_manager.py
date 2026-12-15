# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""A memory manager: a small generative model that writes memory operations.

A decision model (:mod:`memorizz.decision_models`) answers a typed question
with a probability. A memory manager does the writing instead: it reads
today's date, the memories an agent already holds and the latest turn, and
replies with the operations to carry out::

    {"operations": [{"op": "RETAIN", "type": "semantic", "content": "Lives in Leeds"}]}

After a turn the operations are RETAIN (a new fact, event or preference),
REFINE (a stored memory changed, or was wrong), FORGET, ASK_USER (the message
conflicts with a memory without saying anything changed) and NOOP. In a
background consolidation pass they are MERGE, RESOLVE, SUMMARISE and NOOP.

The model only proposes. Code checks every operation before anything is
written (:func:`check_operations`): an unknown memory id, a second change to
one memory in the same pass or a missing field is skipped and logged. Dates
are never the model's: an event carries the user's own time words in
``when`` and :func:`resolve_when` works the date out.

Use it on an agent::

    agent = MemAgent(model=..., memory_provider=provider,
                     memory_manager="finetuned:<run id>")   # or a model folder

or on its own::

    manager = MemoryManager.load("~/models/memory-manager")
    reply = manager.turn("I moved to Leeds last week", memories=[...])
    reply.operations

The prompts and generation settings travel with the model, in
``memorizz_manager.json`` beside its weights (:class:`ManagerManifest`), so
a model trained on one wording is never asked with another.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

#: The file beside a manager model's weights that holds its contract.
MANIFEST_FILE = "memorizz_manager.json"
#: The operations schema this module reads and writes.
SCHEMA = "operations-v2"
LAYOUT = "tags-v1"

TURN_SYSTEM = """You are the memory manager for a personal AI assistant.
You get today's date, the user's existing long-term memories and the latest conversation turn. Decide what to do with memory.

Operations:
- RETAIN: a new durable fact, event or preference about the user. One operation per fact. Fields: op, type, content. Events also have when.
- REFINE: an existing memory has changed, or the user says it was wrong. Fields: op, id, type, content. If the fact changed, end the content with "(previously <old value>)". If it was wrong, do not.
- FORGET: the user asks to forget an existing memory. Fields: op, id, reason.
- ASK_USER: the message conflicts with an existing memory but does not say anything changed. Fields: op, id, question.
- NOOP: nothing to do. Fields: op.

Memory types: semantic (facts about the user), episodic (events that happened), procedural (how the user wants the assistant to behave).
when is the time words from the message, copied exactly, such as "last Saturday" or "on 3 March". Use null if the message does not say when. Do not work out the date.
Write content as a short phrase with no subject, such as "Lives in Leeds". Keep the user's verb: signing up for a race is not running it. Leave time words out of the content.
Do not store small talk, questions, hypotheticals, facts about other people, passing states such as being tired, hungry or sore, or facts already in memory.
Reply with JSON only: {"operations": [...]}"""

CONSOLIDATE_SYSTEM = """You are the memory manager for a personal AI assistant, running a background consolidation pass.
You get today's date and a list of the user's long-term memories. Each has the date it was recorded.

Operations:
- MERGE: two memories state the same fact in different words. Fields: op, ids, type, content.
- RESOLVE: two memories give different values for the same fact. The most recently recorded one wins. Fields: op, ids, type, content. End the content with "(previously <old value>)".
- SUMMARISE: three or more events on one theme are all older than 90 days. Fields: op, ids, content. End the content with the months covered, such as "(2026-03 to 2026-05)".
- NOOP: nothing to consolidate. Fields: op.

Leave every other memory alone.
Reply with JSON only: {"operations": [...]}"""

TURN, CONSOLIDATE = "turn", "consolidate"
TASKS = (TURN, CONSOLIDATE)
TYPES = {"semantic", "episodic", "procedural"}
#: The fields each operation must carry.
NEEDS: Dict[str, Tuple[str, ...]] = {
    "RETAIN": ("type", "content"),
    "REFINE": ("id", "type", "content"),
    "FORGET": ("id",),
    "ASK_USER": ("id", "question"),
    "MERGE": ("ids", "type", "content"),
    "RESOLVE": ("ids", "type", "content"),
    "SUMMARISE": ("ids", "content"),
    "NOOP": (),
}
TURN_OPS = ("RETAIN", "REFINE", "FORGET", "ASK_USER", "NOOP")
CONSOLIDATE_OPS = ("MERGE", "RESOLVE", "SUMMARISE", "NOOP")
OPS_BY_TASK = {TURN: TURN_OPS, CONSOLIDATE: CONSOLIDATE_OPS}
GENERATION = {
    "max_new_tokens": 320,
    "repetition_penalty": 1.1,
    "temperature": 0.0,
    "enable_thinking": False,
}
#: The five scores a manager is judged on, best first.
METRICS = ("ops_exact", "content_f1", "date_exact", "schema_valid", "json_valid")


def today() -> date:
    """Today, as the manager is told it (the machine's local date)."""
    return datetime.now().date()


# -- what the model reads ------------------------------------------------------

WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def _day(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if value is None or value == "":
        return today()
    return date.fromisoformat(str(value)[:10])


def day_text(day: Any) -> str:
    """A date with its weekday, so "last Saturday" can be read against it:
    ``2026-12-14 (Monday)``."""
    day = _day(day)
    return f"{day.isoformat()} ({WEEKDAYS[day.weekday()]})"


#: The reply every turn shows when the model does not read the real one. Of
#: the acknowledgements the v2 model saw in training, the one it did best
#: with when every turn carried the same reply.
NEUTRAL_REPLY = "Good to know."


def shown_reply(manifest: Optional["ManagerManifest"], reply: Any) -> str:
    """What the model reads on the ``assistant:`` line: the reply itself for
    a model trained on real replies, else the manifest's neutral reply."""
    manifest = manifest or ManagerManifest()
    if manifest.reads_reply:
        return str(reply or "")
    return str(manifest.neutral_reply or "")


def turn_prompt(
    today: Any, memories: Sequence[Mapping[str, Any]], user_msg: str, assistant_msg: str
) -> str:
    view = [
        {"id": m["id"], "type": m["type"], "content": m["content"]} for m in memories
    ]
    return (
        f"<today>{day_text(today)}</today>\n"
        f"<existing_memories>\n{json.dumps(view, ensure_ascii=False)}\n</existing_memories>\n"
        f"<latest_turn>\nuser: {user_msg}\nassistant: {assistant_msg}\n</latest_turn>"
    )


def consolidate_prompt(today: Any, memories: Sequence[Mapping[str, Any]]) -> str:
    keys = ("id", "type", "content", "recorded", "event_date")
    view = [{k: m.get(k) for k in keys} for m in memories]
    return (
        f"<today>{day_text(today)}</today>\n"
        f"<memories>\n{json.dumps(view, ensure_ascii=False)}\n</memories>"
    )


def messages_for(
    example: Mapping[str, Any], manifest: Optional["ManagerManifest"] = None
) -> List[Dict[str, str]]:
    """The chat messages a manager reads for one example (``task``, ``today``,
    ``memories`` and, for a turn, ``user`` and ``assistant``)."""
    manifest = manifest or ManagerManifest()
    if example.get("task") == CONSOLIDATE:
        system = manifest.consolidate_system
        prompt = consolidate_prompt(example.get("today"), example.get("memories") or [])
    else:
        system = manifest.turn_system
        prompt = turn_prompt(
            example.get("today"),
            example.get("memories") or [],
            str(example.get("user") or ""),
            shown_reply(manifest, example.get("assistant")),
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]


def completion_for(operations: Sequence[Mapping[str, Any]]) -> str:
    """The reply a manager is trained to give for ``operations``."""
    return json.dumps({"operations": list(operations)}, ensure_ascii=False)


# -- dates are worked out in code ----------------------------------------------

NUMBERS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "a couple of": 2,
    "a few": 3,
}
UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
MONTHS = [date(2000, m, 1).strftime("%B").lower() for m in range(1, 13)]
SAME_DAY = (
    "today",
    "this morning",
    "this afternoon",
    "this evening",
    "tonight",
    "just now",
)
LOOSE = {"last week": 7, "last month": 30}


def _named_day(text: str, today: date) -> Optional[date]:
    names = "|".join(MONTHS)
    m = re.search(
        rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?(?: of)? (?P<m>{names})(?:,? (?P<y>\d{{4}}))?",
        text,
    ) or re.search(
        rf"\b(?P<m>{names}) (?P<d>\d{{1,2}})(?:st|nd|rd|th)?\b(?:,? (?P<y>\d{{4}}))?",
        text,
    )
    if not m:
        return None
    for year in [int(m["y"])] if m["y"] else [today.year, today.year - 1]:
        try:
            found = date(year, MONTHS.index(m["m"]) + 1, int(m["d"]))
        except ValueError:
            continue
        if m["y"] or found <= today:
            return found
    return None


def _days_back(text: str, today: date) -> Optional[int]:
    m = re.search(
        r"\b(a couple of|a few|\w+) (day|week|month|year)s? (?:ago|back)\b", text
    )
    if m and (m[1].isdigit() or m[1] in NUMBERS):
        return (int(m[1]) if m[1].isdigit() else NUMBERS[m[1]]) * UNIT_DAYS[m[2]]
    if "yesterday" in text or "last night" in text:
        return 2 if "before yesterday" in text else 1
    if any(words in text for words in SAME_DAY):
        return 0
    m = re.search(r"\b(" + "|".join(WEEKDAYS).lower() + r")\b", text)
    if m:
        return (today.weekday() - [d.lower() for d in WEEKDAYS].index(m[1])) % 7 or 7
    return next((days for words, days in LOOSE.items() if words in text), None)


def resolve_when(phrase: Any, today: Any) -> Optional[str]:
    """The date a time phrase means, read against ``today``: "last Saturday"
    on 2026-04-20 is ``2026-04-18``. None when the phrase names no day
    ("recently"): the caller then keeps the user's words and no date."""
    if not isinstance(phrase, str) or not phrase.strip():
        return None
    today = _day(today)
    text = " ".join(phrase.lower().split())
    found = _named_day(text, today)
    if found:
        return found.isoformat()
    back = _days_back(text, today)
    return (today - timedelta(days=back)).isoformat() if back is not None else None


# -- reading and scoring a reply -----------------------------------------------


def op_is_valid(o: Any) -> bool:
    if not isinstance(o, dict) or o.get("op") not in NEEDS:
        return False
    if any(not o.get(name) for name in NEEDS[o["op"]]):
        return False
    if "type" in NEEDS[o["op"]] and o["type"] not in TYPES:
        return False
    if "ids" not in NEEDS[o["op"]]:
        return True
    ids = o["ids"] if isinstance(o["ids"], list) else []
    return len(ids) >= 2 and len(set(map(str, ids))) == len(ids)


def parse_ops(text: Any) -> Tuple[Optional[List[Any]], bool]:
    """``(operations, schema_ok)`` from a reply; ``(None, False)`` when it is
    not JSON with an ``operations`` list."""
    text = str(text or "")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None, False
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None, False
    ops = data.get("operations") if isinstance(data, dict) else None
    if not isinstance(ops, list):
        return None, False
    return ops, all(op_is_valid(o) for o in ops)


def op_key(o: Any) -> Tuple[str, ...]:
    if not isinstance(o, dict):
        return ("INVALID",)
    op = str(o.get("op"))
    if op in ("REFINE", "FORGET", "ASK_USER"):
        return (op, str(o.get("id")))
    if op == "RETAIN":
        return (op, str(o.get("type")))
    if op in ("MERGE", "RESOLVE", "SUMMARISE"):
        ids = o.get("ids") if isinstance(o.get("ids"), list) else []
        return (op, ",".join(sorted(map(str, ids))))
    return (op,)


def same_ops(a: Iterable[Any], b: Iterable[Any]) -> bool:
    return sorted(map(op_key, a)) == sorted(map(op_key, b))


def _tokens(text: Any) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def token_f1(a: Any, b: Any) -> float:
    left, right = _tokens(a), _tokens(b)
    if not left or not right:
        return float(left == right)
    pool = list(right)
    common = 0
    for token in left:
        if token in pool:
            pool.remove(token)
            common += 1
    if not common:
        return 0.0
    precision, recall = common / len(left), common / len(right)
    return 2 * precision * recall / (precision + recall)


def best_match(gold_op: Mapping[str, Any], ops: Iterable[Any]) -> Optional[Dict]:
    same = [o for o in ops if isinstance(o, dict) and op_key(o) == op_key(gold_op)]
    if not same:
        return None
    return max(same, key=lambda o: token_f1(o.get("content"), gold_op.get("content")))


def score(
    prediction_text: Any, gold_ops: Sequence[Mapping[str, Any]], today: Any
) -> Dict[str, Any]:
    """One reply against its gold operations: whether it parsed, obeyed the
    schema and chose the same operations, plus a word-overlap F1 for each
    gold content and whether each gold event's date came out the same."""
    ops, schema_ok = parse_ops(prediction_text)
    out: Dict[str, Any] = {
        "json_valid": ops is not None,
        "schema_valid": bool(schema_ok),
        "ops_exact": ops is not None and same_ops(ops, gold_ops),
        "content_f1": [],
        "date_exact": [],
    }
    for gold in gold_ops:
        match = best_match(gold, ops or [])
        if gold.get("content"):
            out["content_f1"].append(
                token_f1(match.get("content"), gold["content"]) if match else 0.0
            )
        if "when" in gold:
            out["date_exact"].append(
                bool(match)
                and resolve_when(match.get("when"), today)
                == resolve_when(gold["when"], today)
            )
    return out


def summarise(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Scores over many replies: shares for the three yes/no checks, pooled
    means for content and dates (None when no example had one)."""
    n = len(results)

    def share(name: str) -> float:
        return round(sum(bool(r[name]) for r in results) / n, 4) if n else 0.0

    def pooled(name: str) -> Optional[float]:
        values = [float(v) for r in results for v in r[name]]
        return round(sum(values) / len(values), 4) if values else None

    return {
        "n": n,
        "json_valid": share("json_valid"),
        "schema_valid": share("schema_valid"),
        "ops_exact": share("ops_exact"),
        "date_exact": pooled("date_exact"),
        "content_f1": pooled("content_f1"),
    }


def report(
    examples: Sequence[Mapping[str, Any]], replies: Sequence[Any]
) -> Dict[str, Any]:
    """The scores of ``replies`` to ``examples`` (each with ``operations``,
    ``today``, ``task`` and ``scenario``): overall, per task and
    ``by_scenario`` (the share of each scenario's examples whose operations
    matched), with each example's own result in ``rows``."""
    rows = [
        score(reply, example.get("operations") or [], example.get("today"))
        for example, reply in zip(examples, replies)
    ]
    out = summarise(rows)
    out["count"] = out["n"]
    for task in TASKS:
        mine = [r for r, e in zip(rows, examples) if (e.get("task") or TURN) == task]
        if mine:
            out[task] = summarise(mine)
    scenarios: Dict[str, List[bool]] = {}
    for row, example in zip(rows, examples):
        scenarios.setdefault(str(example.get("scenario") or "other"), []).append(
            bool(row["ops_exact"])
        )
    out["by_scenario"] = {
        name: {"n": len(hits), "ops_exact": round(sum(hits) / len(hits), 4)}
        for name, hits in sorted(scenarios.items())
    }
    # One number per example, for paired tests between two models.
    out["per_example"] = [int(bool(r["ops_exact"])) for r in rows]
    ids = [example.get("example_id") for example in examples]
    if ids and all(ids):
        out["per_item"] = {
            str(i): float(bool(r["ops_exact"])) for i, r in zip(ids, rows)
        }
    return out


# -- the rules code enforces ----------------------------------------------------


@dataclass
class CheckedOp:
    """One operation the model proposed and what the code decided."""

    op: Dict[str, Any]
    status: str  # "apply", "skip" or "noop"; "applied"/"failed" once carried out
    reason: str = ""
    result: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"op": self.op, "status": self.status}
        if self.reason:
            out["reason"] = self.reason
        if self.result:
            out["result"] = self.result
        return out


_STOP = {
    "the", "and", "for", "has", "had", "was", "were", "are", "with", "that",
    "this", "their", "from", "have", "been", "not", "does", "did", "its",
    "his", "her", "they", "them", "who", "what", "when", "user",
}  # fmt: skip


def _stems(text: Any) -> set:
    return {t[:5] for t in _tokens(text) if len(t) >= 3 and t not in _STOP}


_TIME_FILLER = {"on", "the", "of", "in", "at", "a", "an", "this", "about", "around"}


def when_was_said(phrase: Any, message: Any) -> bool:
    """Whether the time words of an event are the user's: each word of the
    phrase (small joining words aside) is in the message, a number also as
    the start of one ("3" in "3rd"). The model is told to copy them; one it
    made up, or took from elsewhere in its prompt, would date the event
    wrongly."""
    said = _tokens(message)
    for word in _tokens(phrase):
        if word in _TIME_FILLER or word in said:
            continue
        if word.isdigit() and any(
            other.startswith(word) and not other[len(word) : len(word) + 1].isdigit()
            for other in said
        ):
            continue
        return False
    return True


def grounded(content: Any, message: Any) -> bool:
    """Whether a retained fact rests on the message: at least one of its
    content words (by its first letters, so "lives" meets "live") is in what
    the user wrote. The model writes a phrase, not a quote, so this is the
    check that stands where the extractor's copied-phrase rule stood."""
    wanted = _stems(content)
    return not wanted or bool(wanted & _stems(message))


def check_operations(
    operations: Any,
    memories: Sequence[Mapping[str, Any]],
    task: str = TURN,
    *,
    message: Optional[str] = None,
) -> List[CheckedOp]:
    """Decide which proposed operations may be carried out.

    Skipped, with the reason: an operation that is not an object, has an
    unknown ``op`` or lacks a field; one that belongs to the other task; one
    naming a memory id that was not shown; a second change to a memory
    already changed in this pass (the first wins); a RETAIN that says what a
    shown memory already says; and, when ``message`` is given, a RETAIN none
    of whose words are in it, or a REFINE whose new value shares none or is
    the value already stored.
    MERGE, RESOLVE and SUMMARISE need two or more different memories. A
    RETAIN whose ``when`` is not in the message is kept without it (the
    reason says so)."""
    known = {str(m.get("id")): m for m in memories}
    held = {_norm(m.get("content")) for m in memories}
    allowed = OPS_BY_TASK.get(task, TURN_OPS)
    touched: set = set()
    kept: set = set()
    out: List[CheckedOp] = []
    for raw in operations if isinstance(operations, list) else []:
        op = dict(raw) if isinstance(raw, dict) else {"value": raw}
        name = op.get("op")
        if not op_is_valid(raw):
            reason = (
                f"unknown operation {name!r}"
                if not isinstance(raw, dict) or name not in NEEDS
                else "MERGE, RESOLVE and SUMMARISE need two or more different memories"
                if "ids" in NEEDS[name]
                and all(op.get(f) for f in NEEDS[name] if f != "ids")
                and (name == "SUMMARISE" or op.get("type") in TYPES)
                else "a required field is missing or not valid"
            )
            out.append(CheckedOp(op, "skip", reason))
            continue
        if name not in allowed:
            out.append(CheckedOp(op, "skip", f"{name} is not a {task} operation"))
            continue
        if name == "NOOP":
            out.append(CheckedOp(op, "noop"))
            continue
        targets = (
            [str(i) for i in op["ids"]]
            if "ids" in op and "ids" in NEEDS[name]
            else [str(op["id"])]
            if "id" in NEEDS[name]
            else []
        )
        unknown = [t for t in targets if t not in known]
        if unknown:
            out.append(CheckedOp(op, "skip", f"unknown memory id {', '.join(unknown)}"))
            continue
        again = [t for t in targets if t in touched]
        if again:
            out.append(
                CheckedOp(
                    op, "skip", f"{', '.join(again)} was already changed in this pass"
                )
            )
            continue
        if name == "RETAIN":
            said = _norm(op.get("content"))
            if said in held or said in kept:
                out.append(CheckedOp(op, "skip", "already in memory"))
                continue
            if message is not None and not grounded(op.get("content"), message):
                out.append(CheckedOp(op, "skip", "not in what the user wrote"))
                continue
            kept.add(said)
            if (
                message is not None
                and op.get("when")
                and not when_was_said(op["when"], message)
            ):
                # Kept, undated: the fact is the user's, the time words are not.
                undated = {**op, "when": None}
                out.append(
                    CheckedOp(
                        undated,
                        "apply",
                        f"the time words {op['when']!r} are not in the message: "
                        "stored without a date",
                    )
                )
                continue
        if (
            name == "REFINE"
            and message is not None
            and not grounded(_new_part(op.get("content")), message)
        ):
            # The new value has to come from the message, as a new fact does.
            out.append(CheckedOp(op, "skip", "not in what the user wrote"))
            continue
        if name == "REFINE" and _norm(_new_part(op.get("content"))) == _norm(
            _new_part(known[targets[0]].get("content"))
        ):
            # "Trained for a marathon (previously trained for a marathon)".
            out.append(CheckedOp(op, "skip", "the value did not change"))
            continue
        touched.update(targets)
        out.append(CheckedOp(op, "apply"))
    return out


def _new_part(content: Any) -> str:
    """A refined memory without its "(previously ...)" tail, which repeats
    the old value and not the message."""
    return re.sub(r"\(\s*previously[^)]*\)", " ", str(content or ""), flags=re.I)


def _norm(text: Any) -> str:
    return " ".join(_tokens(text))


def slug(content: Any, words: int = 6) -> str:
    """A stable attribute name for a free-text memory: its first words,
    without the "(previously ...)" tail. ``Lives in Leeds`` -> ``lives_in_leeds``."""
    text = re.sub(r"\(.*?\)", " ", str(content or ""))
    return "_".join(_tokens(text)[:words])[:64] or "memory"


_PREFERENCE = re.compile(
    r"^(?:prefers?|likes?|loves?|enjoys?|dislikes?|hates?|favou?rite|"
    r"(?:does not|doesn't|do not|don't) (?:like|enjoy|want|eat|drink)|"
    r"is a fan of|is into|would rather|cannot stand|can't stand)\b",
    re.IGNORECASE,
)


def fact_kind(op: Mapping[str, Any]) -> str:
    """MemoRizz's kind for a retained memory: ``event`` for episodic,
    ``preference`` when the content states a taste, else ``fact``."""
    if op.get("type") == "episodic":
        return "event"
    return "preference" if _PREFERENCE.match(str(op.get("content") or "")) else "fact"


# -- the contract that ships with a model ---------------------------------------


@dataclass(frozen=True)
class ManagerManifest:
    """What a manager model was trained to read and how it is run. Saved as
    ``memorizz_manager.json`` beside the weights and versioned with them; a
    folder without one is read with these defaults (the contract of
    memory-manager v2)."""

    name: str = "memorizz-memory-manager"
    version: str = "2"
    schema: str = SCHEMA
    layout: str = LAYOUT
    base_model: str = ""
    turn_system: str = TURN_SYSTEM
    consolidate_system: str = CONSOLIDATE_SYSTEM
    generation: Mapping[str, Any] = field(default_factory=lambda: dict(GENERATION))
    #: The most memories shown to the model in one call.
    max_memories: int = 24
    #: Whether the model is shown the assistant's reply to the turn. Off:
    #: the ``assistant:`` line of the layout holds ``neutral_reply`` for
    #: every turn, in training and in use.
    #:
    #: Off by default for two reasons, both measured on the v2 model. A real
    #: reply restates what the assistant remembers, and the model stores the
    #: restatement as new facts and borrows its time words. And in the data
    #: the model was trained on, the reply gives the answer away ("Sorry
    #: about that, fixed." follows every correction, "That's nice to hear."
    #: every remark about someone else), so the model reads the operation
    #: off the reply. Turn it on only for a model trained on real replies.
    reads_reply: bool = False
    #: What stands on the ``assistant:`` line when the reply is not shown.
    neutral_reply: str = NEUTRAL_REPLY
    run_id: str = ""
    trained_at: str = ""
    metrics: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: Optional[Mapping[str, Any]]) -> "ManagerManifest":
        value = dict(value or {})
        known = {name for name in cls.__dataclass_fields__}
        data = {key: value[key] for key in value if key in known}
        if "generation" in data:
            data["generation"] = {**GENERATION, **dict(data["generation"] or {})}
        manifest = cls(**data)
        if manifest.schema != SCHEMA:
            raise ValueError(
                f"This memory manager writes {manifest.schema!r} operations; "
                f"this MemoRizz reads {SCHEMA!r}"
            )
        if manifest.layout != LAYOUT:
            raise ValueError(
                f"This memory manager reads the {manifest.layout!r} prompt layout; "
                f"this MemoRizz writes {LAYOUT!r}"
            )
        return manifest

    @classmethod
    def load(cls, folder: Any) -> "ManagerManifest":
        path = Path(str(folder)).expanduser() / MANIFEST_FILE
        if not path.is_file():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def to_dict(self) -> Dict[str, Any]:
        return {
            name: (
                dict(getattr(self, name))
                if isinstance(getattr(self, name), Mapping)
                else getattr(self, name)
            )
            for name in self.__dataclass_fields__
        }

    def save(self, folder: Any) -> Path:
        path = Path(str(folder)).expanduser() / MANIFEST_FILE
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return path


# -- which manager ---------------------------------------------------------------

BACKENDS = {
    "finetuned": "a manager fine-tuned in MemoRizz",
    "local": "a model folder on this machine",
    "llm": "a MemoRizz LLM provider",
    "custom": "your own function",
}
_ON = {"true", "on", "yes", "1"}
_OFF = {"", "off", "none", "false", "no", "0"}
#: ``finetuned`` with no run id: the manager swapped in on the Fine-tuning page.
ACTIVE = "active"
ACTIVE_SETTING = "active:memory_manager"


def _custom_name(function: Any) -> str:
    return (
        getattr(function, "__name__", None)
        or getattr(type(function), "__name__", None)
        or "custom"
    )


def _is_provider(value: Any) -> bool:
    return any(
        callable(getattr(value, name, None)) for name in ("generate_text", "generate")
    ) and not isinstance(value, type)


def _looks_like_path(text: str) -> bool:
    return (
        text.startswith(("~", ".", "/"))
        or os.sep in text
        or Path(text).expanduser().is_dir()
    )


@dataclass(frozen=True)
class MemoryManagerConfig:
    """Which memory manager an agent uses; ``from_value(None)`` is None."""

    backend: str
    #: A run id (``finetuned``), a folder (``local``) or a display name.
    model: Optional[str] = None
    #: A provider's saved config (``llm``), so the agent can be reloaded.
    llm: Optional[Mapping[str, Any]] = field(default=None, compare=False)
    #: Your own ``(system, prompt) -> str`` or provider object; kept in this
    #: process only.
    function: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(
                f"Unknown memory manager {self.backend!r}; use "
                '"finetuned:<run id>", a model folder, an LLM provider or a function'
            )
        if self.backend == "local" and not self.model:
            raise ValueError("A local memory manager needs its model folder")

    @classmethod
    def from_value(cls, value: Any) -> Optional["MemoryManagerConfig"]:
        """``None``/``False``/``"off"`` is none; ``True`` or ``"finetuned"``
        is the manager in use on the Fine-tuning page; ``"finetuned:<run
        id>"``; a model folder; a mapping (``backend``, ``model``, or an LLM
        config with ``provider``); a MemoRizz LLM provider such as
        ``Liquid("lfm3-1.7b")``; or your own ``(system, prompt) -> str``."""
        if value is None or value is False:
            return None
        if isinstance(value, cls):
            return value
        if value is True:
            return cls("finetuned", ACTIVE)
        if isinstance(value, (str, os.PathLike)):
            text = str(value).strip()
            if text.lower() in _OFF:
                return None
            if text.lower() in _ON:
                return cls("finetuned", ACTIVE)
            backend, _, model = text.partition(":")
            backend = backend.strip().lower()
            if backend == "finetuned":
                return cls("finetuned", model.strip() or ACTIVE)
            if backend == "local" and model.strip():
                return cls("local", model.strip())
            if backend == "custom":
                return cls("custom", model.strip() or "custom")
            if _looks_like_path(text):
                return cls("local", text)
            raise ValueError(
                f"{text!r} is not a memory manager: use "
                '"finetuned:<run id>" or the path of a model folder'
            )
        if isinstance(value, Mapping):
            backend = str(value.get("backend") or "").strip().lower()
            if backend in _OFF and not value.get("provider"):
                return None
            if backend == "llm" or (not backend and value.get("provider")):
                llm = dict(value.get("llm") or value)
                llm.pop("backend", None)
                label = str(
                    value.get("model")
                    or "/".join(
                        str(llm[k]) for k in ("provider", "model") if llm.get(k)
                    )
                )
                return cls("llm", label or None, llm=llm)
            model = value.get("model")
            if backend == "custom":
                return cls("custom", str(model or "custom"))
            if backend == "finetuned":
                return cls("finetuned", str(model or ACTIVE))
            return cls(backend, str(model) if model else None)
        if _is_provider(value):
            config = None
            try:
                config = value.get_config()
            except Exception:
                config = None
            label = (
                "/".join(str(config[k]) for k in ("provider", "model") if config.get(k))
                if isinstance(config, Mapping)
                else _custom_name(value)
            )
            return cls(
                "llm",
                label or _custom_name(value),
                llm=dict(config) if isinstance(config, Mapping) else None,
                function=value,
            )
        if callable(value):
            return cls("custom", _custom_name(value), function=value)
        raise TypeError(
            "A memory manager is 'finetuned:<run id>', a model folder, a mapping, "
            "an LLM provider or a function"
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"backend": self.backend}
        if self.model:
            out["model"] = self.model
        if self.backend == "llm" and self.llm:
            # Keys never belong in a saved agent; the provider reads its own.
            out["llm"] = {
                key: value
                for key, value in dict(self.llm).items()
                if "key" not in key.lower() and "token" not in key.lower()
            }
        return out

    @property
    def spec(self) -> str:
        return f"{self.backend}:{self.model}" if self.model else self.backend

    @property
    def label(self) -> str:
        if self.backend == "finetuned":
            return (
                "fine-tuned manager in use"
                if self.model in (None, ACTIVE)
                else f"fine-tuned manager · {self.model}"
            )
        if self.backend == "local":
            return f"local manager · {Path(str(self.model)).name}"
        if self.backend == "llm":
            return f"LLM · {self.model}" if self.model else "LLM"
        return f"custom · {self.model}"


def manager_setting(value: Any) -> Any:
    """A feature's memory-manager switch, normalised and hashable: None (the
    agent's own manager, when it has one), ``False`` (never, on this path),
    ``True`` (the agent's own, else the one in use), a spec such as
    ``"finetuned:<run id>"`` or ``"local:<folder>"``, or your own function
    or provider."""
    if value is None:
        return None
    if value is False or (isinstance(value, str) and value.strip().lower() in _OFF):
        return False
    if value is True or (isinstance(value, str) and value.strip().lower() in _ON):
        return True
    config = MemoryManagerConfig.from_value(value)
    if config is None:
        return False
    if config.function is not None:
        return config.function
    if config.backend == "llm":
        raise ValueError(
            "Pass an LLM provider as a memory manager on the agent "
            "(memory_manager=...); a feature's switch takes True, False, "
            '"finetuned:<run id>" or a model folder'
        )
    return config.spec


def saved_setting(value: Any) -> Any:
    """A feature's switch as it is saved: your own function by name only."""
    value = manager_setting(value)
    if callable(value):
        return f"custom:{_custom_name(value)}"
    return value


def resolve(
    value: Any, default: Optional[MemoryManagerConfig] = None
) -> Optional[MemoryManagerConfig]:
    """A feature's switch as a manager: None is the agent's own (``default``,
    which may be none), ``True`` the agent's own or else the one in use,
    ``False`` none; anything else names its own."""
    if value is False:
        return None
    if value is None:
        return default
    if value is True:
        return default or MemoryManagerConfig("finetuned", ACTIVE)
    return MemoryManagerConfig.from_value(value)


# -- running a model -------------------------------------------------------------

_LOCAL: Dict[str, Tuple[Any, Any, str]] = {}
_LOCAL_LOCK = threading.Lock()
_GENERATE_LOCKS: Dict[str, threading.Lock] = {}
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin", "adapter_model.safetensors")


def run_model_dir(run_id: str) -> Path:
    """Where a fine-tuning run keeps its trained model on this machine."""
    from .finetune.store import RunFiles, finetune_home

    return RunFiles(finetune_home() / "runs" / str(run_id)).model_dir


def active_record(provider: Any) -> Optional[Dict[str, Any]]:
    """The manager in use (swapped in on the Fine-tuning page): its run id
    and model folder, or None."""
    if provider is None:
        return None
    from .finetune.store import FineTuneStore

    try:
        value = FineTuneStore(provider).get_setting(ACTIVE_SETTING)
    except Exception:
        return None
    if isinstance(value, Mapping):
        return dict(value) if value.get("run_id") else None
    return {"run_id": str(value)} if value else None


def active_run(provider: Any) -> Optional[str]:
    """The run id of the manager in use, or None."""
    record = active_record(provider)
    return str(record["run_id"]) if record else None


def folder_problem(folder: Any) -> Optional[str]:
    """Why a model folder cannot be loaded, in plain words; None when it can."""
    path = Path(str(folder)).expanduser()
    if not path.is_dir():
        return f"No model folder at {path}"
    if not (path / "config.json").is_file():
        return f"{path} has no config.json: it is not a model folder"
    names = {item.name for item in path.iterdir()}
    if not any(
        name in names or any(n.startswith("model-") for n in names)
        for name in WEIGHT_FILES
    ):
        return (
            f"{path} has a tokenizer and a config but no weights "
            "(model.safetensors). Copy the model's weights into it."
        )
    return None


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_local(folder: str) -> Tuple[Any, Any, str]:
    """A model folder (merged weights, or a LoRA adapter beside its base's
    name) loaded once for the process."""
    found = _LOCAL.get(folder)
    if found is not None:
        return found
    from .decision_models import note_model_load

    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    with _LOCAL_LOCK:
        found = _LOCAL.get(folder)
        if found is None:
            problem = folder_problem(folder)
            if problem:
                raise RuntimeError(problem)
            try:
                import torch
                from transformers import AutoTokenizer
            except ImportError as exc:
                from .extras import install_command

                raise RuntimeError(
                    "A local memory manager runs on this machine with torch and "
                    f"transformers: {install_command(['huggingface'])}"
                ) from exc
            device = _device()
            dtype = torch.float32 if device == "cpu" else torch.bfloat16
            path = Path(folder)
            tokenizer = AutoTokenizer.from_pretrained(folder)
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            # By transformers' own classes: with the d1 decision model in the
            # same process the Auto classes no longer load LFM3 (see
            # finetune.bases.load_causal_lm).
            from .finetune.bases import load_causal_lm

            if (path / "adapter_config.json").is_file() and not (
                path / "model.safetensors"
            ).is_file():
                from peft import PeftModel

                adapter = json.loads((path / "adapter_config.json").read_text())
                base = load_causal_lm(
                    str(adapter["base_model_name_or_path"]), dtype=dtype
                )
                model = PeftModel.from_pretrained(base, folder)
            else:
                model = load_causal_lm(folder, dtype=dtype)
            model = model.to(device).eval()
            found = (tokenizer, model, device)
            _LOCAL[folder] = found
            _GENERATE_LOCKS[folder] = threading.Lock()
    note_model_load(Path(folder).name, started_at, time.perf_counter() - started)
    return found


def unload_local(folder: Optional[str] = None) -> None:
    """Free a loaded manager's memory (every one when no folder is given)."""
    with _LOCAL_LOCK:
        for key in [folder] if folder else list(_LOCAL):
            _LOCAL.pop(str(key), None)
            _GENERATE_LOCKS.pop(str(key), None)


def chat_text(tokenizer: Any, messages: List[Dict[str, str]], thinking: bool) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:  # LFM3, Qwen3: answer directly, without reasoning first
        return tokenizer.apply_chat_template(
            messages, enable_thinking=thinking, **kwargs
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def generate_batch(
    tokenizer: Any,
    model: Any,
    device: str,
    conversations: Sequence[List[Dict[str, str]]],
    settings: Optional[Mapping[str, Any]] = None,
    max_length: int = 4096,
) -> List[str]:
    """Greedy replies to several conversations at once."""
    import torch

    settings = {**GENERATION, **dict(settings or {})}
    texts = [
        chat_text(tokenizer, list(messages), bool(settings.get("enable_thinking")))
        for messages in conversations
    ]
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    ).to(device)
    options: Dict[str, Any] = {
        "max_new_tokens": int(settings.get("max_new_tokens") or 320),
        "repetition_penalty": float(settings.get("repetition_penalty") or 1.0),
        "pad_token_id": tokenizer.pad_token_id,
    }
    temperature = float(settings.get("temperature") or 0.0)
    if temperature > 0:
        options.update(do_sample=True, temperature=temperature)
    else:
        # The model's own generation_config may sample; a manager never does.
        options.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    with torch.no_grad():
        output = model.generate(**inputs, **options)
    new = output[:, inputs["input_ids"].shape[1] :]
    texts = [
        text.strip() for text in tokenizer.batch_decode(new, skip_special_tokens=True)
    ]
    del output, inputs
    if device == "mps":
        # Apple's GPU caches a block per tensor shape; prompts come in many.
        torch.mps.empty_cache()
    return texts


def _provider_reply(model: Any, system: str, prompt: str) -> str:
    """One reply from a MemoRizz LLM provider."""
    generate = getattr(model, "generate", None)
    if callable(generate):
        response = generate(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ]
        )
        if isinstance(response, str):
            return response
        choices = getattr(response, "choices", None)
        if choices:
            message = getattr(choices[0], "message", None)
            return str(getattr(message, "content", "") or "")
        return str(response or "")
    return str(model.generate_text(f"{system}\n\n{prompt}") or "")


@dataclass
class ManagerReply:
    """What a manager said about one turn or one consolidation pass."""

    task: str
    today: str
    memories: List[Dict[str, Any]]
    raw: str = ""
    #: None when the reply was not JSON with an ``operations`` list: the
    #: caller then falls back to the background model.
    operations: Optional[List[Any]] = None
    schema_valid: bool = False
    checked: List[CheckedOp] = field(default_factory=list)
    model: str = ""
    seconds: float = 0.0
    error: str = ""
    loads: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.operations is not None

    @property
    def to_apply(self) -> List[CheckedOp]:
        return [item for item in self.checked if item.status == "apply"]

    @property
    def skipped(self) -> List[CheckedOp]:
        return [item for item in self.checked if item.status == "skip"]

    def summary(self) -> str:
        """Operation names only, never the text: ``RETAIN ×2, REFINE`` (with
        what was skipped), for a trace or a log line."""
        if not self.ok:
            return f"no usable reply ({self.error or 'not JSON'})"
        counts: Dict[str, int] = {}
        for item in self.checked:
            if item.status != "skip":
                name = str(item.op.get("op"))
                counts[name] = counts.get(name, 0) + 1
        said = ", ".join(
            f"{name} ×{n}" if n > 1 else name for name, n in counts.items()
        )
        skipped = len(self.skipped)
        if skipped:
            said = f"{said or 'nothing'} · {skipped} skipped"
        return said or "NOOP"

    def details(self) -> List[str]:
        """One line per operation, for a trace: its name, the kind of memory
        and what the code did with it (``RETAIN episodic · applied``), with
        the reason when the code stepped in. Never the memory's text."""
        said = {"apply": "to apply", "skip": "skipped", "noop": "nothing to do"}
        lines: List[str] = []
        for item in self.checked:
            name = " ".join(
                str(part) for part in (item.op.get("op"), item.op.get("type")) if part
            )
            line = f"{name or 'operation'} · {said.get(item.status, item.status)}"
            if item.reason:
                # A reason can quote the model's own words (the time words it
                # gave); the trace keeps the reason without them.
                reason = re.sub(r"\s*(['\"]).*?\1", "", item.reason)
                line = f"{line} · {clip(reason, 160)}"
            lines.append(line)
        return lines

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "today": self.today,
            "memories": self.memories,
            "raw": self.raw,
            "valid": self.ok,
            "schema_valid": self.schema_valid,
            "operations": [item.to_dict() for item in self.checked],
            "model": self.model,
            "seconds": round(self.seconds, 3),
            **({"error": self.error} if self.error else {}),
        }


class MemoryManager:
    """A model that reads a turn, or a list of memories, and writes the
    memory operations to carry out. It proposes; it writes nothing itself.

    ``model`` is a model folder, ``"finetuned:<run id>"``, a MemoRizz LLM
    provider, your own ``(system, prompt) -> str``, or a
    :class:`MemoryManagerConfig`. ``provider`` (a memory provider) is only
    needed for ``"finetuned"`` with no run id, to find the manager in use.
    """

    def __init__(
        self,
        model: Any,
        *,
        manifest: Optional[ManagerManifest] = None,
        provider: Any = None,
        grounding: bool = True,
    ) -> None:
        config = MemoryManagerConfig.from_value(model)
        if config is None:
            raise ValueError("A memory manager needs a model")
        self.config = config
        self.grounding = bool(grounding)
        self._provider = provider
        self._folder: Optional[str] = None
        self._llm: Any = None
        if config.backend in ("finetuned", "local"):
            self._folder = self._resolve_folder()
        elif config.backend == "llm":
            self._llm = config.function
            if self._llm is None and config.llm:
                from .llms.llm_factory import create_llm_provider

                self._llm = create_llm_provider(dict(config.llm))
            if self._llm is None:
                raise ValueError("This memory manager's LLM provider was not saved")
        elif config.function is None:
            raise ValueError(
                f"The memory manager function {config.model!r} is not in this "
                "process: pass it again with with_memory_manager(...)"
            )
        self.manifest = manifest or (
            ManagerManifest.load(self._folder) if self._folder else ManagerManifest()
        )

    @classmethod
    def load(cls, folder: Any, **options: Any) -> "MemoryManager":
        """The manager in a model folder (weights, tokenizer and, when it was
        trained by MemoRizz, ``memorizz_manager.json``)."""
        return cls(MemoryManagerConfig("local", str(folder)), **options)

    def _resolve_folder(self) -> str:
        config = self.config
        if config.backend == "local":
            return str(Path(str(config.model)).expanduser().resolve())
        run_id = config.model
        if run_id in (None, ACTIVE):
            record = active_record(self._provider)
            if not record:
                raise RuntimeError(
                    "No fine-tuned memory manager is in use yet: train one on "
                    "the Fine-tuning page and swap it in, or name a run with "
                    '"finetuned:<run id>"'
                )
            # A run can be trained to a folder outside this machine's home.
            folder = record.get("model_dir")
            if folder and Path(str(folder)).is_dir():
                return str(folder)
            run_id = record["run_id"]
        return str(run_model_dir(str(run_id)))

    @property
    def label(self) -> str:
        if self._folder:
            return (
                Path(self._folder).name
                if self.config.backend == "local"
                else (f"finetuned:{Path(self._folder).parent.name}")
            )
        return self.config.label

    @property
    def problem(self) -> Optional[str]:
        """Why this manager cannot run right now, or None."""
        return folder_problem(self._folder) if self._folder else None

    # -- generating ---------------------------------------------------------

    def generate(self, system: str, prompt: str) -> str:
        """One raw reply."""
        return self.generate_many([(system, prompt)])[0]

    def generate_many(self, items: Sequence[Tuple[str, str]]) -> List[str]:
        if self._folder:
            tokenizer, model, device = _load_local(self._folder)
            with _GENERATE_LOCKS[self._folder]:
                return generate_batch(
                    tokenizer,
                    model,
                    device,
                    [
                        [
                            {"role": "system", "content": system},
                            {"role": "user", "content": prompt},
                        ]
                        for system, prompt in items
                    ],
                    self.manifest.generation,
                )
        if self._llm is not None:
            return [_provider_reply(self._llm, s, p) for s, p in items]
        return [str(self.config.function(s, p) or "") for s, p in items]

    def _ask(
        self,
        task: str,
        system: str,
        prompt: str,
        memories: List[Dict[str, Any]],
        day: date,
        message: Optional[str],
    ) -> ManagerReply:
        from .decision_models import model_loads

        reply = ManagerReply(
            task=task, today=day.isoformat(), memories=memories, model=self.label
        )
        started = time.perf_counter()
        with model_loads() as loads:
            try:
                reply.raw = self.generate(system, prompt)
            except Exception as exc:
                reply.error = f"{type(exc).__name__}: {exc}"[:300]
                logger.warning("The memory manager could not answer: %s", exc)
        reply.loads = list(loads)
        waited = sum(float(load.get("duration_ms") or 0) for load in loads) / 1000
        reply.seconds = max(0.0, time.perf_counter() - started - waited)
        if reply.error:
            return reply
        reply.operations, reply.schema_valid = parse_ops(reply.raw)
        if reply.operations is None:
            reply.error = "the reply was not JSON with an operations list"
            return reply
        reply.checked = check_operations(
            reply.operations,
            memories,
            task,
            message=message if self.grounding else None,
        )
        return reply

    def turn(
        self,
        user: str,
        assistant: str = "",
        *,
        memories: Sequence[Mapping[str, Any]] = (),
        today: Any = None,
    ) -> ManagerReply:
        """The operations for one turn. ``memories`` are the active memories
        to show, each ``{"id", "type", "content"}`` (ids are yours: short ones
        such as ``m1`` are what the model was trained on)."""
        day = _day(today)
        view = [
            {
                "id": str(m["id"]),
                "type": str(m.get("type") or "semantic"),
                "content": str(m.get("content") or ""),
            }
            for m in list(memories)[: self.manifest.max_memories]
        ]
        # The reply is logged with the call either way; whether the model
        # reads it is the manifest's choice (ManagerManifest.reads_reply).
        shown = shown_reply(self.manifest, clip(assistant, 600))
        prompt = turn_prompt(day, view, clip(user), shown)
        return self._ask(TURN, self.manifest.turn_system, prompt, view, day, user)

    def consolidate(
        self, memories: Sequence[Mapping[str, Any]], *, today: Any = None
    ) -> ManagerReply:
        """The operations for a consolidation pass over ``memories``, each
        ``{"id", "type", "content", "recorded", "event_date"}``."""
        day = _day(today)
        view = [
            {
                "id": str(m["id"]),
                "type": str(m.get("type") or "semantic"),
                "content": str(m.get("content") or ""),
                "recorded": m.get("recorded"),
                "event_date": m.get("event_date"),
            }
            for m in list(memories)[: self.manifest.max_memories]
        ]
        prompt = consolidate_prompt(day, view)
        return self._ask(
            CONSOLIDATE, self.manifest.consolidate_system, prompt, view, day, None
        )

    def answer(self, example: Mapping[str, Any]) -> str:
        """The raw reply to a dataset example (for scoring)."""
        messages = messages_for(example, self.manifest)
        return self.generate(messages[0]["content"], messages[1]["content"])


def clip(text: Any, limit: int = 2000) -> str:
    """A message on one line, cut to ``limit`` characters at a word."""
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " …"


_MANAGERS: Dict[Tuple[Any, ...], MemoryManager] = {}
_MANAGERS_LOCK = threading.Lock()


def manager_for(config: Optional[MemoryManagerConfig], provider: Any = None):
    """The :class:`MemoryManager` a config names, built once per process (a
    function or provider object is its own key). None for no config."""
    if config is None:
        return None
    run = (
        active_run(provider)
        if config.backend == "finetuned" and config.model in (None, ACTIVE)
        else None
    )
    key = (config.backend, config.model, run, id(config.function))
    with _MANAGERS_LOCK:
        found = _MANAGERS.get(key)
        if found is None:
            found = _MANAGERS[key] = MemoryManager(config, provider=provider)
        return found


# -- the learning-loop log -------------------------------------------------------

CALL_RECORD = "manager_call"
QUESTION_RECORD = "manager_question"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ManagerLog:
    """What a memory manager was shown and what it did, kept in the memory
    provider for the learning loop: one record per call (the turn, the
    memories the model saw, its raw reply, which operations were carried out
    or skipped), any correction a person made to it, and the questions it
    asked the user."""

    def __init__(self, provider: Any) -> None:
        from .finetune.store import FineTuneStore

        self.store = FineTuneStore(provider)

    # calls
    def record_call(self, agent_id: str, call: Dict[str, Any]) -> Dict[str, Any]:
        import uuid

        record = {
            "call_id": call.get("call_id") or f"mc_{uuid.uuid4().hex[:12]}",
            "agent_id_of": str(agent_id or ""),
            "created_at": _now(),
            "correction": None,
            **call,
        }
        record["updated_at"] = record["created_at"]
        self.store._put(CALL_RECORD, record["call_id"], str(agent_id or ""), record)
        return record

    def call(self, call_id: str) -> Optional[Dict[str, Any]]:
        return self.store._get(CALL_RECORD, str(call_id))

    def calls(
        self,
        agent_id: Optional[str] = None,
        *,
        task: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        rows = [
            row
            for row in self.store._list(CALL_RECORD, agent_id or None)
            if task is None or row.get("task") == task
        ]
        rows.sort(key=lambda row: str(row.get("created_at") or ""), reverse=True)
        return rows[:limit] if limit else rows

    def correct(
        self,
        call_id: str,
        operations: Sequence[Mapping[str, Any]],
        *,
        by: str = "",
        note: str = "",
    ) -> Dict[str, Any]:
        """Say what the manager should have written for a call. The call,
        with this label, becomes a training example (:meth:`as_example`)."""
        record = self.call(call_id)
        if record is None:
            raise ValueError(f"No memory manager call {call_id}")
        ops = [dict(op) for op in operations] or [{"op": "NOOP"}]
        bad = [op for op in ops if not op_is_valid(op)]
        if bad:
            raise ValueError(
                f"Not a valid operation: {json.dumps(bad[0], ensure_ascii=False)}"
            )
        record["correction"] = {
            "operations": ops,
            "by": str(by or ""),
            "note": str(note or "")[:500],
            "at": _now(),
        }
        record["updated_at"] = _now()
        self.store._put(CALL_RECORD, record["call_id"], record["agent_id_of"], record)
        return record

    def confirm(self, call_id: str, *, by: str = "") -> Dict[str, Any]:
        """Say a call was right as it stood: its own operations (those that
        were not skipped) become its label."""
        record = self.call(call_id)
        if record is None:
            raise ValueError(f"No memory manager call {call_id}")
        ops = [
            item["op"]
            for item in record.get("operations") or []
            if item.get("status") != "skip" and op_is_valid(item.get("op"))
        ]
        return self.correct(call_id, ops, by=by, note="confirmed as it stood")

    def delete_call(self, call_id: str) -> bool:
        return self.store._delete(str(call_id))

    @staticmethod
    def as_example(record: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """A logged call as a dataset example (input and label), when a
        person corrected or confirmed it; None otherwise."""
        correction = record.get("correction")
        if not isinstance(correction, Mapping):
            return None
        return {
            "input": {
                "task": record.get("task") or TURN,
                "today": record.get("today"),
                "memories": record.get("memories") or [],
                "user": record.get("user") or "",
                "assistant": record.get("assistant") or "",
            },
            "label": {"operations": list(correction.get("operations") or [])},
            "scenario": "production",
            "call_id": record.get("call_id"),
        }

    # questions
    def ask(self, agent_id: str, question: Dict[str, Any]) -> Dict[str, Any]:
        import uuid

        record = {
            "question_id": f"mq_{uuid.uuid4().hex[:12]}",
            "agent_id_of": str(agent_id or ""),
            "status": "open",
            "created_at": _now(),
            **question,
        }
        record["updated_at"] = record["created_at"]
        self.store._put(
            QUESTION_RECORD, record["question_id"], str(agent_id or ""), record
        )
        return record

    def question(self, question_id: str) -> Optional[Dict[str, Any]]:
        return self.store._get(QUESTION_RECORD, str(question_id))

    def questions(
        self, agent_id: Optional[str] = None, *, status: Optional[str] = "open"
    ) -> List[Dict[str, Any]]:
        rows = [
            row
            for row in self.store._list(QUESTION_RECORD, agent_id or None)
            if status is None or row.get("status") == status
        ]
        rows.sort(key=lambda row: str(row.get("created_at") or ""), reverse=True)
        return rows

    def close_question(
        self, question_id: str, status: str, **fields: Any
    ) -> Dict[str, Any]:
        record = self.question(question_id)
        if record is None:
            raise ValueError(f"No memory question {question_id}")
        record.update(status=status, updated_at=_now(), **fields)
        self.store._put(
            QUESTION_RECORD, record["question_id"], record["agent_id_of"], record
        )
        return record


__all__ = [
    "ACTIVE",
    "CONSOLIDATE",
    "CONSOLIDATE_OPS",
    "CONSOLIDATE_SYSTEM",
    "CheckedOp",
    "MANIFEST_FILE",
    "METRICS",
    "ManagerLog",
    "ManagerManifest",
    "ManagerReply",
    "MemoryManager",
    "MemoryManagerConfig",
    "NEEDS",
    "TURN",
    "TURN_OPS",
    "TURN_SYSTEM",
    "check_operations",
    "completion_for",
    "consolidate_prompt",
    "day_text",
    "manager_for",
    "manager_setting",
    "messages_for",
    "parse_ops",
    "report",
    "resolve",
    "resolve_when",
    "shown_reply",
    "when_was_said",
    "score",
    "summarise",
    "turn_prompt",
]
