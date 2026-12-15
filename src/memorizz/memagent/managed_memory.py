# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Carrying out a memory manager's operations for an agent.

The manager (:mod:`memorizz.memory_manager`) proposes operations over
memories it knows by short ids (``m1``, ``m2``). This module builds that
view from where the agent's memories live, and carries each checked
operation out there:

==================  ========================================================
RETAIN semantic     an entity fact on the user's record (kind ``fact`` or
                    ``preference``), through ``file_entity_facts``
RETAIN episodic     an entity fact of kind ``event``; its date comes from
                    the user's time words (``resolve_when``), never the model
RETAIN procedural   a procedure: a skill when the agent recalls skills, else
                    a note in the ``procedures`` namespace
REFINE              the value is replaced; the old one moves to the
                    attribute's history (or the old note is hidden)
FORGET              the fact is retired (the note or skill hidden); nothing
                    is deleted and it can be brought back
ASK_USER            a question is queued for the user; nothing is written
==================  ========================================================

Every call is logged for the learning loop (:class:`ManagerLog`): the turn,
the memories the model saw, its raw reply and what was carried out or
skipped.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .. import memory_manager as mm

logger = logging.getLogger(__name__)

#: The namespace manager facts go to when the agent has no entity memory.
FACTS_STORE_NOTES = "notes"
SOURCE = "memory_manager"


def _self_names() -> frozenset:
    from .entity_policy import SELF_NAMES

    return SELF_NAMES


def user_record(
    policy: Any, records: Sequence[Mapping[str, Any]]
) -> Optional[Mapping[str, Any]]:
    """The record that holds the user's own facts: the policy's, else the
    one flagged as the user, else the one named "user"."""
    if getattr(policy, "active", False):
        return policy.self_record(list(records))
    flagged = named = None
    for record in records or []:
        metadata = record.get("metadata") if isinstance(record, Mapping) else None
        if isinstance(metadata, Mapping) and metadata.get("is_self"):
            flagged = flagged or record
        if " ".join(str(record.get("name") or "").casefold().split()) in _self_names():
            named = named or record
    return flagged or named


def attribute_content(attribute: Mapping[str, Any]) -> str:
    """An entity attribute as the manager reads it. One the manager wrote is
    its own phrase; one written another way reads ``Name: value``."""
    name = str(attribute.get("name") or "")
    value = " ".join(str(attribute.get("value") or "").split())
    if str(attribute.get("source") or "").startswith(SOURCE) or mm.slug(value) == name:
        return value
    label = name.replace("_", " ").strip()
    return f"{label[:1].upper()}{label[1:]}: {value}" if label else value


def _date(value: Any) -> Optional[str]:
    text = str(value or "")[:10]
    return text if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) else None


def attribute_rows(record: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The user's record as manager memories (without ids), each with the
    ``ref`` that says where it lives."""
    rows = []
    if not record:
        return rows
    for attribute in record.get("attributes") or []:
        if not isinstance(attribute, Mapping) or not attribute.get("name"):
            continue
        episodic = attribute.get("kind") == "event"
        rows.append(
            {
                "type": "episodic" if episodic else "semantic",
                "content": attribute_content(attribute)[:300],
                "recorded": _date(
                    attribute.get("created_at") or attribute.get("updated_at")
                ),
                "event_date": _date(attribute.get("valid_from")) if episodic else None,
                "ref": {
                    "store": "entity",
                    "entity_id": str(record.get("entity_id") or ""),
                    "entity": record.get("name"),
                    "name": str(attribute["name"]),
                    "kind": attribute.get("kind"),
                    "value": attribute.get("value"),
                    "pinned": bool(attribute.get("pinned")),
                },
            }
        )
    return rows


def _note_rows(
    agent: Any, namespace: str, kind: str, *, memory_id: str, user_id: Any, query: str
) -> List[Dict[str, Any]]:
    from ..learning.consolidation import _row_id, _row_text
    from ..long_term.semantic.knowledge_base import KnowledgeBase
    from .utils.context_dedup import is_suppressed

    try:
        found = KnowledgeBase(agent.memory_provider).retrieve_knowledge_by_query(
            query, namespace=namespace, limit=8, user_id=user_id
        )
    except Exception as exc:
        logger.debug("The memory manager could not read %s notes: %s", namespace, exc)
        return []
    rows = []
    for row in found or []:
        if (
            not isinstance(row, dict)
            or is_suppressed(row)
            or not _row_id(row)
            or not _row_text(row)
            or row.get("memory_id") not in (None, memory_id)
        ):
            continue
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        rows.append(
            {
                "type": kind,
                "content": " ".join(_row_text(row).split())[:300],
                "recorded": _date(row.get("created_at") or row.get("timestamp")),
                "event_date": _date(metadata.get("event_date")),
                "ref": {
                    "store": "note",
                    "row_id": _row_id(row),
                    "namespace": namespace,
                    "value": _row_text(row),
                },
            }
        )
    return rows


def _skill_rows(agent: Any, user_id: Any) -> List[Dict[str, Any]]:
    if agent.skillbox is None or not agent.skill_retrieval:
        return []
    from ..long_term.procedural.skillbox import SkillStatus

    rows = []
    try:
        skills = agent.skillbox.list_skills(statuses=(SkillStatus.ACTIVE,))
    except Exception as exc:
        logger.debug("The memory manager could not read skills: %s", exc)
        return []
    for skill in skills:
        baseline = skill.baseline if isinstance(skill.baseline, dict) else {}
        if skill.user_id != user_id or not baseline.get("stated_by_user"):
            continue
        rows.append(
            {
                "type": "procedural",
                "content": " ".join(str(skill.content or "").split())[:300],
                "recorded": _date(getattr(skill, "created_at", None)),
                "event_date": None,
                "ref": {
                    "store": "skill",
                    "skill_id": skill.skill_id,
                    "name": skill.name,
                    "value": skill.content,
                },
            }
        )
    return rows


def number(
    rows: List[Dict[str, Any]], *, message: str = "", limit: int = 24
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Give the memories short ids (``m1`` is the oldest). Over ``limit``,
    the ones that share words with the message stay, then the newest."""
    if len(rows) > limit:
        wanted = mm._stems(message)

        def rank(item: Tuple[int, Dict[str, Any]]) -> Tuple[int, str, int]:
            index, row = item
            return (
                len(wanted & mm._stems(row["content"])),
                str(row.get("recorded") or ""),
                index,
            )

        keep = sorted(enumerate(rows), key=rank, reverse=True)[:limit]
        rows = [row for _, row in sorted(keep, key=lambda item: item[0])]
    rows = sorted(rows, key=lambda row: str(row.get("recorded") or ""))
    view, refs = [], {}
    for index, row in enumerate(rows, 1):
        short = f"m{index}"
        view.append({"id": short, **{k: v for k, v in row.items() if k != "ref"}})
        refs[short] = row["ref"]
    return view, refs


class ManagedMemory:
    """One agent's memories as a manager sees and changes them."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.provider = agent.memory_provider

    # -- where things live --------------------------------------------------

    @property
    def entity_facts(self) -> bool:
        agent = self.agent
        manager = getattr(agent, "entity_memory_manager", None)
        return bool(
            getattr(agent, "_entity_memory_enabled", False)
            and manager
            and manager.is_enabled()
        )

    def entities(self) -> Any:
        from ..long_term.semantic.entity_memory import EntityMemory

        return EntityMemory(
            self.provider,
            attribute_history_limit=self.agent.entity_policy.attribute_history_limit,
        )

    def log(self) -> mm.ManagerLog:
        return mm.ManagerLog(self.provider)

    def view(
        self,
        *,
        memory_id: str,
        entity_memory_id: Optional[str],
        user_id: Any,
        message: str,
        limit: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Any]:
        """``(memories, refs, user record)`` for one turn."""
        from .memory_routing import PROCEDURES_NAMESPACE, REMEMBERED_NAMESPACE

        agent = self.agent
        rows: List[Dict[str, Any]] = []
        record = None
        if self.entity_facts and entity_memory_id:
            records = self.entities().list_entities(
                memory_id=entity_memory_id, user_id=user_id
            )
            record = user_record(agent.entity_policy, records)
            rows.extend(attribute_rows(record))
        else:
            rows.extend(
                _note_rows(
                    agent,
                    REMEMBERED_NAMESPACE,
                    "semantic",
                    memory_id=memory_id,
                    user_id=user_id,
                    query=message,
                )
            )
            for row in rows:
                if row.get("event_date"):
                    row["type"] = "episodic"
        skills = _skill_rows(agent, user_id)
        rows.extend(
            skills
            if agent.skillbox is not None and agent.skill_retrieval
            else _note_rows(
                agent,
                PROCEDURES_NAMESPACE,
                "procedural",
                memory_id=memory_id,
                user_id=user_id,
                query=message,
            )
        )
        view, refs = number(rows, message=message, limit=limit)
        return view, refs, record

    # -- one turn -----------------------------------------------------------

    def turn(
        self, manager: mm.MemoryManager, item: Mapping[str, Any], today: Any = None
    ) -> Optional[Dict[str, Any]]:
        """Have the manager read one turn and carry out what it writes.

        Returns the receipt, or None when the reply could not be used (the
        caller then falls back to the background model)."""
        memory_id = str(item.get("memory_id") or "")
        user_id = item.get("user_id")
        day = mm._day(today) if today is not None else mm.today()
        started_at = datetime.now(timezone.utc)
        view, refs, record = self.view(
            memory_id=memory_id,
            entity_memory_id=item.get("entity_memory_id"),
            user_id=user_id,
            message=str(item.get("text") or ""),
            limit=manager.manifest.max_memories,
        )
        reply = manager.turn(
            str(item.get("text") or ""),
            str(item.get("response") or ""),
            memories=view,
            today=day,
        )
        call_id = f"mc_{_hex()}"
        if reply.ok:
            self._apply(reply, refs, record, item=item, call_id=call_id, day=day)
        receipt = self._finish(
            manager, reply, item, call_id=call_id, started_at=started_at
        )
        return receipt if reply.ok else None

    def _finish(
        self,
        manager: mm.MemoryManager,
        reply: mm.ManagerReply,
        item: Mapping[str, Any],
        *,
        call_id: str,
        started_at: datetime,
    ) -> Dict[str, Any]:
        agent = self.agent
        try:
            self.log().record_call(
                agent.agent_id,
                {
                    "call_id": call_id,
                    **reply.to_dict(),
                    "user": mm.clip(item.get("text")),
                    "assistant": mm.clip(item.get("response"), 600),
                    "memory_id": item.get("memory_id"),
                    "entity_memory_id": item.get("entity_memory_id"),
                    "user_id": item.get("user_id"),
                    "thread_id": item.get("thread_id"),
                    "fallback": not reply.ok,
                },
            )
        except Exception as exc:
            logger.warning("Logging a memory manager call failed: %s", exc)
        record = getattr(agent, "_record_decision", None)
        if callable(record):
            try:
                record(
                    {
                        "feature": "memory manager",
                        "model": reply.model,
                        "backend": manager.config.backend,
                        "count": 1,
                        "answers": [reply.summary()],
                        "details": reply.details(),
                        "loads": reply.loads,
                        "status": "success" if reply.ok else "error",
                        "duration_ms": round(reply.seconds * 1000, 3),
                        "started_at": started_at,
                    }
                )
            except Exception:
                logger.debug("Tracing a memory manager call failed", exc_info=True)
        done = [c for c in reply.checked if c.status == "applied"]
        return {
            "stored": bool(done),
            "memory_type": "memory_manager",
            "memory_id": item.get("memory_id"),
            "source": SOURCE,
            "call_id": call_id,
            "operations": [c.to_dict() for c in reply.checked],
            "reason": f"Memory manager: {reply.summary()}",
        }

    def _apply(
        self,
        reply: mm.ManagerReply,
        refs: Mapping[str, Mapping[str, Any]],
        record: Optional[Mapping[str, Any]],
        *,
        item: Mapping[str, Any],
        call_id: str,
        day: Any,
    ) -> None:
        from ..memory_history import memory_change_context

        agent = self.agent
        with memory_change_context(
            actor=f"agent:{agent.agent_id}",
            source=f"{SOURCE}:{call_id}",
            agent_id=agent.agent_id,
            label="Remembered (memory manager)",
        ):
            facts: List[Tuple[mm.CheckedOp, Dict[str, Any]]] = []
            for checked in reply.to_apply:
                op = checked.op
                try:
                    name = op["op"]
                    ref = refs.get(str(op.get("id"))) if "id" in op else None
                    if name == "RETAIN" and op["type"] == "procedural":
                        checked.result = self._keep_procedure(op, item, call_id)
                    elif name == "RETAIN":
                        fact = self._fact(op, record, item, day)
                        if self.entity_facts and item.get("entity_memory_id"):
                            facts.append((checked, fact))
                            continue
                        checked.result = self._keep_note(op, fact, item, call_id)
                    elif name == "REFINE" and ref["store"] == "entity":
                        if ref.get("pinned"):
                            checked.status = "skip"
                            checked.reason = "the user pinned this value"
                            continue
                        fact = self._fact(op, record, item, day, ref=ref)
                        facts.append((checked, fact))
                        continue
                    elif name == "REFINE":
                        checked.result = self._replace(op, ref, item, call_id)
                    elif name == "FORGET":
                        checked.result = self._forget(op, ref, item, call_id)
                    elif name == "ASK_USER":
                        checked.result = self._ask(op, ref, reply, item, call_id)
                    checked.status = "applied"
                except Exception as exc:
                    checked.status = "failed"
                    checked.reason = f"{type(exc).__name__}: {exc}"[:200]
                    logger.warning("A memory manager operation failed: %s", exc)
            if facts:
                self._file(facts, record, item, call_id)

    # -- the operations -----------------------------------------------------

    def _fact(
        self,
        op: Mapping[str, Any],
        record: Optional[Mapping[str, Any]],
        item: Mapping[str, Any],
        day: Any,
        ref: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        policy = self.agent.entity_policy
        content = " ".join(str(op["content"]).split())[:500]
        fact: Dict[str, Any] = {
            # With an identity key the user's record is found by key; without
            # one, by the record's own id and name.
            "entity": "user"
            if policy.active or not record
            else str(record.get("name") or "user"),
            "entity_type": "person",
            "attribute": ref["name"] if ref else mm.slug(content),
            "value": content,
            "kind": (ref or {}).get("kind") if ref else mm.fact_kind(op),
        }
        if not fact["kind"]:
            fact["kind"] = mm.fact_kind(op)
        if record and not policy.active:
            fact["entity_id"] = str(record.get("entity_id") or "")
        if item.get("thread_id"):
            fact["thread_id"] = str(item["thread_id"])
        if ref:
            # "(previously X)" says the fact changed; without it the stored
            # value was wrong and the new one takes its dates.
            fact["correction"] = "(previously" not in content.lower()
            fact["replaces"] = ref.get("value")
        said = op.get("when")
        if op.get("type") == "episodic" and isinstance(said, str) and said.strip():
            fact["when_said"] = " ".join(said.split())[:80]
            resolved = mm.resolve_when(said, day)
            if resolved:
                fact["valid_from"] = resolved
        return fact

    def _file(
        self,
        facts: List[Tuple[mm.CheckedOp, Dict[str, Any]]],
        record: Optional[Mapping[str, Any]],
        item: Mapping[str, Any],
        call_id: str,
    ) -> None:
        from .memory_routing import file_entity_facts

        try:
            stored = file_entity_facts(
                self.entities(),
                [fact for _, fact in facts],
                memory_id=item["entity_memory_id"],
                user_id=item.get("user_id"),
                routing={"confidence": 0.8},
                source=f"{SOURCE}:{call_id}",
                policy=self.agent.entity_policy,
                self_record=record if self.agent.entity_policy.active else None,
            )
        except Exception as exc:
            for checked, _ in facts:
                checked.status = "failed"
                checked.reason = f"{type(exc).__name__}: {exc}"[:200]
            logger.warning("Filing the memory manager's facts failed: %s", exc)
            return
        by_name = {str(row["attribute"]).casefold(): row for row in stored}
        for checked, fact in facts:
            row = by_name.get(str(fact["attribute"]).casefold())
            if row is None:
                checked.status = "skip"
                checked.reason = "a stronger or pinned value kept it out"
                continue
            checked.status = "applied"
            checked.result = {
                "stored_as": "entity_memory",
                "entity_id": row["entity_id"],
                "attribute": row["attribute"],
                **(
                    {"event_date": fact["valid_from"]} if fact.get("valid_from") else {}
                ),
                **({"when_said": fact["when_said"]} if fact.get("when_said") else {}),
            }

    def _metadata(
        self, item: Mapping[str, Any], call_id: str, **extra: Any
    ) -> Dict[str, Any]:
        metadata = {
            "memory_id": item.get("memory_id"),
            "agent_id": self.agent.agent_id,
            "source": f"{SOURCE}:{call_id}",
            **{key: value for key, value in extra.items() if value is not None},
        }
        if item.get("thread_id"):
            metadata["thread_id"] = str(item["thread_id"])
        return metadata

    def _keep_note(
        self,
        op: Mapping[str, Any],
        fact: Mapping[str, Any],
        item: Mapping[str, Any],
        call_id: str,
    ) -> Dict[str, Any]:
        """A fact for an agent without entity memory: a note it recalls."""
        from .memory_routing import REMEMBERED_NAMESPACE

        written = self.agent._remember_knowledge(
            fact["value"],
            namespace=REMEMBERED_NAMESPACE,
            memory_id=str(item["memory_id"]),
            user_id=item.get("user_id"),
            metadata=self._metadata(
                item,
                call_id,
                memory_kind=fact.get("kind"),
                event_date=fact.get("valid_from"),
                when_said=fact.get("when_said"),
            ),
        )
        return {"stored_as": "knowledge_base", **written}

    def _keep_procedure(
        self, op: Mapping[str, Any], item: Mapping[str, Any], call_id: str
    ) -> Dict[str, Any]:
        from .memory_routing import PROCEDURES_NAMESPACE

        agent = self.agent
        content = " ".join(str(op["content"]).split())[:800]
        name = content[:80]
        if agent.skillbox is not None and agent.skill_retrieval:
            return agent._procedure_as_skill(
                {"name": name, "when": "", "evidence": mm.clip(item.get("text"), 300)},
                content,
                item.get("user_id"),
                item.get("thread_id"),
            )
        written = agent._remember_knowledge(
            content,
            namespace=PROCEDURES_NAMESPACE,
            memory_id=str(item["memory_id"]),
            user_id=item.get("user_id"),
            metadata=self._metadata(
                item, call_id, memory_kind="procedure", procedure_name=name
            ),
        )
        return {
            "stored_as": "knowledge_base",
            "namespace": PROCEDURES_NAMESPACE,
            **written,
        }

    def _replace(
        self,
        op: Mapping[str, Any],
        ref: Mapping[str, Any],
        item: Mapping[str, Any],
        call_id: str,
    ) -> Dict[str, Any]:
        """REFINE of a note or a skill: the new one is written and the old
        one hidden (kept)."""
        agent = self.agent
        content = " ".join(str(op["content"]).split())[:800]
        if ref["store"] == "skill":
            return agent._procedure_as_skill(
                {
                    "name": ref["name"],
                    "when": "",
                    "evidence": mm.clip(item.get("text"), 300),
                },
                content,
                item.get("user_id"),
                item.get("thread_id"),
            )
        written = agent._remember_knowledge(
            content,
            namespace=ref["namespace"],
            memory_id=str(item["memory_id"]),
            user_id=item.get("user_id"),
            metadata=self._metadata(item, call_id, replaces=ref["row_id"]),
        )
        new_id = written.get("knowledge_base_id")
        if new_id and ref["row_id"] not in (written.get("superseded") or []):
            agent._supersede_knowledge(
                ref["row_id"], by=str(new_id), relation="the user said it changed"
            )
        return {"stored_as": "knowledge_base", "replaced": ref["row_id"], **written}

    def _forget(
        self,
        op: Mapping[str, Any],
        ref: Mapping[str, Any],
        item: Mapping[str, Any],
        call_id: str,
    ) -> Dict[str, Any]:
        agent = self.agent
        reason = str(op.get("reason") or "the user asked to forget it")[:300]
        by = f"{SOURCE}:{call_id}"
        if ref["store"] == "entity":
            retired = self.entities().retire_attributes(
                ref["entity_id"],
                memory_id=item["entity_memory_id"],
                user_id=item.get("user_id"),
                retirements=[{"name": ref["name"], "reason": reason}],
                retired_by=by,
                # The user's own request reaches a value they pinned.
                include_pinned=True,
            )
            if not retired:
                raise ValueError("the fact was no longer there")
            return {"retired": ref["name"], "entity_id": ref["entity_id"], "by": by}
        if ref["store"] == "skill":
            from ..long_term.procedural.skillbox import SkillStatus

            agent.skillbox.set_status(
                ref["skill_id"], SkillStatus.DEPRECATED, reason=reason
            )
            return {"deprecated": ref["skill_id"]}
        if not agent._supersede_knowledge(ref["row_id"], by=by, relation=reason):
            raise ValueError("the note could not be hidden")
        return {"suppressed": ref["row_id"], "by": by}

    def _ask(
        self,
        op: Mapping[str, Any],
        ref: Mapping[str, Any],
        reply: mm.ManagerReply,
        item: Mapping[str, Any],
        call_id: str,
    ) -> Dict[str, Any]:
        shown = next(
            (m for m in reply.memories if str(m.get("id")) == str(op.get("id"))), {}
        )
        asked = self.log().ask(
            self.agent.agent_id,
            {
                "question": " ".join(str(op["question"]).split())[:400],
                "memory": {"type": shown.get("type"), "content": shown.get("content")},
                "ref": dict(ref),
                "call_id": call_id,
                "said": mm.clip(item.get("text"), 400),
                "memory_id": item.get("memory_id"),
                "entity_memory_id": item.get("entity_memory_id"),
                "user_id": item.get("user_id"),
                "thread_id": item.get("thread_id"),
            },
        )
        return {"question_id": asked["question_id"]}

    # -- questions ----------------------------------------------------------

    def questions(self, status: Optional[str] = "open") -> List[Dict[str, Any]]:
        return self.log().questions(self.agent.agent_id, status=status)

    def answer(
        self, question_id: str, content: Optional[str] = None, *, by: str = ""
    ) -> Dict[str, Any]:
        """Close a question the manager asked. With ``content`` the memory it
        was about is replaced by that text (the old value is kept in its
        history); with none the memory stays as it is."""
        log = self.log()
        question = log.question(question_id)
        if question is None or question.get("agent_id_of") != self.agent.agent_id:
            raise ValueError(f"No memory question {question_id}")
        if question.get("status") != "open":
            raise ValueError("That question was already answered")
        text = " ".join(str(content or "").split())
        if not text:
            return log.close_question(question_id, "dismissed", answered_by=by)
        ref = question.get("ref") or {}
        item = {
            key: question.get(key)
            for key in ("memory_id", "entity_memory_id", "user_id", "thread_id")
        }
        item["text"] = text
        op = {
            "op": "REFINE",
            "id": "m1",
            "type": (question.get("memory") or {}).get("type") or "semantic",
            "content": text,
        }
        checked = mm.CheckedOp(op, "apply")
        reply = mm.ManagerReply(
            task=mm.TURN, today=mm.today().isoformat(), memories=[], checked=[checked]
        )
        reply.operations = [op]
        record = None
        if ref.get("store") == "entity":
            records = self.entities().list_entities(
                memory_id=item["entity_memory_id"], user_id=item.get("user_id")
            )
            record = next(
                (r for r in records if str(r.get("entity_id")) == ref.get("entity_id")),
                None,
            )
            if record is None:
                raise ValueError("The memory this question was about is gone")
            live = {
                str(a.get("name")): a
                for a in record.get("attributes") or []
                if isinstance(a, Mapping)
            }.get(str(ref.get("name")))
            # As it stands now: a value pinned since stays (unpin it first).
            ref = {
                **ref,
                "pinned": bool((live or {}).get("pinned")),
                "value": (live or {}).get("value"),
            }
        self._apply(
            reply,
            {"m1": ref},
            record,
            item=item,
            call_id=str(question.get("call_id") or question_id),
            day=mm.today(),
        )
        if checked.status != "applied":
            raise ValueError(checked.reason or "The memory could not be changed")
        return log.close_question(
            question_id, "answered", answer=text, answered_by=by, result=checked.result
        )


def _hex() -> str:
    import uuid

    return uuid.uuid4().hex[:12]
