# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""The sidebar's harness rows: what each harness is doing, or what it last said.

A row is one harness conversation: a Codex or Claude Code session the plugin
recorded, or a run started from the console, the CLI or an agent, with the
turns that continued it. A run the harness service is working on is followed
from its recorded steps. A plugin session is followed from the two things it
leaves on disk while a turn is under way: the prompt its hook kept
(``plugin-sessions/<session>.prompt.json``, set aside when the turn ends) and
the end of its session log.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .agent_status import IDLE, RUNNING, WAITING, _preview

# Rows shown in the sidebar.
ROWS = 6
# Runs read to find them (newest first; delegates and old turns are dropped).
SCAN = 80
# How long one answer is reused; several open pages ask every few seconds.
TTL = 2.0
# A turn with nothing written to its log for this long is no longer followed:
# its session was closed or stopped without the hook hearing of it.
QUIET_AFTER = 30 * 60
# The end of a session log read for the current step.
TAIL_BYTES = 96_000
# The newest unfinished prompts looked at.
MAX_LIVE = 24

_ACTIVE = {"queued", "running"}
_FAILED = {"failed", "verification_failed", "budget_exceeded", "interrupted"}
_INTERRUPTED = "[Request interrupted"

_lock = threading.Lock()
# (answered at, rows), or None
_cached: Optional[Any] = None


def _mapping(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _epoch(value: Any) -> Optional[float]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _label(harness: str) -> str:
    from ..metaharness.catalog import HARNESS_LABELS

    if harness == "memagent":
        return "MemAgent"
    return HARNESS_LABELS.get(harness, harness or "Harness")


def _folder(workspace: Any) -> str:
    text = str(workspace or "").rstrip("/")
    return text.rsplit("/", 1)[-1] if text else ""


def _name(harness: str, workspace: Any) -> str:
    folder = _folder(workspace)
    return _label(harness) + (f" · {folder}" if folder else "")


def _first_prompt(text: Any) -> str:
    """A run's task as one line, or nothing when it is a slash command's
    wrapper rather than something the person wrote."""
    line = _preview(text)
    return "" if line.startswith("<") else line


# --------------------------------------------------------------------------
# A session's current step, from the end of its log


def _tail_rows(path: Path) -> List[Dict[str, Any]]:
    """The last complete records of a session log, oldest first."""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            handle.seek(max(0, size - TAIL_BYTES))
            data = handle.read()
    except OSError:
        return []
    lines = data.split(b"\n")
    if size > TAIL_BYTES:
        lines = lines[1:]  # the first is cut off
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue  # still being written, or the cut-off start of one
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _claude_step(row: Dict[str, Any]) -> Optional[str]:
    if row.get("isSidechain"):
        return None
    kind = row.get("type")
    content = _mapping(row.get("message")).get("content")
    if kind == "assistant" and isinstance(content, list):
        for block in reversed(content):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                return "Running " + _preview(block.get("name") or "a tool")
            if block.get("type") == "text" and str(block.get("text") or "").strip():
                return "Writing a reply"
            if block.get("type") in {"thinking", "redacted_thinking"}:
                return "Thinking"
        return None
    if kind == "user":
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    return "Thinking"
                if str(block.get("text") or "").startswith(_INTERRUPTED):
                    return ""
        elif str(content or "").startswith(_INTERRUPTED):
            return ""
        return "Thinking" if not row.get("isMeta") else None
    return None


def _codex_step(row: Dict[str, Any]) -> Optional[str]:
    payload = _mapping(row.get("payload"))
    kind = row.get("type")
    if kind == "event_msg":
        event = str(payload.get("type") or "")
        if event in {"turn_aborted", "task_complete", "error"}:
            return ""
        if event != "item_completed":
            return None
        item = _mapping(payload.get("item"))
        what = str(item.get("type") or "")
    elif kind == "response_item":
        item, what = payload, str(payload.get("type") or "")
    else:
        return None
    lowered = what.lower()
    if lowered in {"usermessage"} or item.get("role") in {"user", "developer"}:
        return "Thinking"
    if "reasoning" in lowered:
        return "Thinking"
    if "message" in lowered:
        return "Writing a reply"
    if "command" in lowered or "exec" in lowered or "shell" in lowered:
        return "Running a command"
    if "call" in lowered or "tool" in lowered:
        tool = item.get("name") or item.get("tool") or "a tool"
        if lowered.endswith("output"):
            return "Thinking"
        return "Running " + _preview(tool)
    if "patch" in lowered or "file" in lowered:
        return "Editing files"
    return None


def session_step(path: Any, harness: str) -> Optional[str]:
    """What a session is on now. ``""`` when its turn was stopped, None when
    the end of the log does not say."""
    if not path:
        return None
    read = _codex_step if harness == "codex" else _claude_step
    for row in reversed(_tail_rows(Path(str(path)).expanduser())):
        step = read(row)
        if step is not None:
            return step
    return None


def _mtime(path: Any) -> Optional[float]:
    try:
        return Path(str(path)).expanduser().stat().st_mtime
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------
# Turns under way in a plugin session


def _sessions_dir() -> Path:
    from .._env_io import memorizz_home

    return memorizz_home() / "plugin-sessions"


def unfinished_prompts(
    folder: Optional[Path] = None, *, now: Optional[float] = None
) -> Dict[str, Dict[str, Any]]:
    """Session ID -> the prompt a session is still working on.

    The plugin's prompt hook keeps each prompt here and its stop hook sets it
    aside, so a file is a turn that has not ended.
    """
    folder = folder or _sessions_dir()
    now = time.time() if now is None else now
    try:
        files = sorted(
            folder.glob("*.prompt.json"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return {}
    found: Dict[str, Dict[str, Any]] = {}
    for item in files[:MAX_LIVE]:
        session_id = item.name[: -len(".prompt.json")]
        if ".saving." in session_id:
            continue  # a finished turn on its way into memory
        try:
            asked_at = item.stat().st_mtime
            payload = json.loads(item.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        log = payload.get("transcript_path") or payload.get("rollout_path")
        last = max(asked_at, _mtime(log) or 0.0)
        if now - last > QUIET_AFTER:
            continue
        found[session_id] = {
            "asked_at": asked_at,
            "log": str(log) if log else "",
            "cwd": str(payload.get("cwd") or ""),
            "prompt": str(payload.get("prompt") or ""),
        }
    return found


def _harness_of_log(path: str) -> str:
    if "/.codex/" in path or "rollout-" in path:
        return "codex"
    return "claude-code"


# --------------------------------------------------------------------------
# Rows


def _run_step(store: Any, run_id: str) -> str:
    """The step a run the service is working on has reached."""
    try:
        counts = store.event_counts([run_id]).get(run_id) or {}
        # Counted by item, so this is at most the number of rows: start a
        # little before that and read on to the end.
        events = store.events(
            run_id, after=max(0, sum(counts.values()) - 12), limit=2000
        )
    except Exception:
        return "Working"
    for event in reversed(events):
        kind = str(getattr(event.type, "value", event.type))
        data = _mapping(event.data)
        if kind == "tool_call":
            tool = data.get("name") or data.get("tool_name") or data.get("tool")
            return "Running " + _preview(tool or "a tool")
        if kind == "command":
            return "Running a command"
        if kind == "file_change":
            return "Editing files"
        if kind == "tool_result":
            return "Thinking"
        if kind == "reasoning":
            return "Thinking"
        if kind == "message":
            if data.get("role") == "user":
                return "Thinking"
            return "Writing a reply"
        if kind == "verification":
            return "Checking the result"
    return "Working"


def _row_for(
    run: Dict[str, Any],
    first: Dict[str, Any],
    *,
    store: Any,
    live: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    task = _mapping(run.get("task"))
    metadata = _mapping(task.get("metadata"))
    result = _mapping(run.get("result"))
    run_id = str(run.get("run_id") or "")
    status = str(run.get("status") or "")
    requested = str(task.get("harness") or "")
    harness = str(run.get("harness") or (requested if requested != "auto" else ""))
    plugin = metadata.get("source") == "plugin"
    conversation = str(metadata.get("conversation_id") or f"hxc-{run_id}")
    at = _epoch(run.get("updated_at") or run.get("finished_at"))

    first_task = _mapping(first.get("task"))
    first_meta = _mapping(first_task.get("metadata"))
    row: Dict[str, Any] = {
        "key": run_id if plugin else conversation,
        "run_id": run_id,
        "conversation_id": "" if plugin else conversation,
        "name": _name(harness, task.get("workspace")),
        "harness": _label(harness),
        "task": _first_prompt(
            first_meta.get("conversation_message") or first_task.get("task")
        ),
        "href": (
            f"/harnesses/runs/{run_id}"
            if plugin or metadata.get("orchestration")
            else f"/harnesses/chat?conversation={conversation}"
        ),
        "state": IDLE,
        "text": "",
        "role": "assistant",
        "at": at,
    }

    if status == "pending_approval":
        row.update(state=WAITING, text="Needs approval", role=None)
        return row
    if status in _ACTIVE:
        row.update(
            state=RUNNING,
            text="Queued" if status == "queued" else _run_step(store, run_id),
            role=None,
            at=_epoch(run.get("started_at") or run.get("created_at")) or at,
        )
        return row

    # A session can be recorded again part-way through a turn (before its
    # context is compacted), so the prompt alone says the turn is under way.
    turn = live.pop(str(metadata.get("session_id") or ""), None) if plugin else None
    if turn is not None:
        step = session_step(turn["log"] or metadata.get("session_log"), harness)
        if step != "":
            row.update(
                state=RUNNING, text=step or "Working", role=None, at=turn["asked_at"]
            )
            return row

    answer = _preview(result.get("final_response"))
    if status in _FAILED or (result and result.get("ok") is False):
        row["failed"] = True
        reason = _preview(result.get("error") or status.replace("_", " "))
        answer = "Failed: " + reason if reason else "Failed"
    elif status == "canceled":
        answer = answer or "Canceled"
    row["text"] = answer
    return row


def _started_rows(
    live: Dict[str, Dict[str, Any]], store: Any
) -> Iterable[Dict[str, Any]]:
    """A session on its first turn: nothing is recorded for it until that
    turn ends, so its row comes from the prompt alone. (Or a session whose
    run is older than the ones read, which still has a page to open.)"""
    from ..metaharness.agent_sessions import session_run_id

    for session_id, turn in live.items():
        harness = _harness_of_log(turn["log"])
        step = session_step(turn["log"], harness)
        if step == "":
            continue
        run_id = session_run_id(harness, session_id)
        yield {
            "key": run_id,
            "run_id": run_id,
            "conversation_id": "",
            "name": _name(harness, turn["cwd"]),
            "harness": _label(harness),
            "task": _first_prompt(turn["prompt"]),
            "href": (
                f"/harnesses/runs/{run_id}" if store.get(run_id) else "/harnesses"
            ),
            "state": RUNNING,
            "text": step or "Working",
            "role": None,
            "at": turn["asked_at"],
        }


def build_rows(
    store: Any,
    *,
    sessions_dir: Optional[Path] = None,
    now: Optional[float] = None,
    limit: int = ROWS,
) -> List[Dict[str, Any]]:
    """The sidebar's harness rows: those at work first, then the newest."""
    runs = [run.to_dict() for run in store.list(limit=SCAN)]
    newest: Dict[str, Dict[str, Any]] = {}
    oldest: Dict[str, Dict[str, Any]] = {}
    for run in runs:  # newest first
        metadata = _mapping(_mapping(run.get("task")).get("metadata"))
        if metadata.get("parent_run_id"):
            continue  # a delegate's share of another run
        key = str(metadata.get("conversation_id") or f"hxc-{run.get('run_id')}")
        newest.setdefault(key, run)
        oldest[key] = run
    live = unfinished_prompts(sessions_dir, now=now)
    rows = [
        _row_for(run, oldest[key], store=store, live=live)
        for key, run in newest.items()
    ]
    rows.extend(_started_rows(live, store))
    rows.sort(key=lambda row: row.get("at") or 0.0, reverse=True)
    rows.sort(key=lambda row: row["state"] == IDLE)
    return rows[: max(1, int(limit))]


def nav_rows() -> List[Dict[str, Any]]:
    """``build_rows`` over the console's run store, reused for a moment."""
    global _cached
    from .state import harness_run_store

    now = time.monotonic()
    with _lock:
        cached = _cached
    if cached and now - cached[0] < TTL:
        return cached[1]
    with harness_run_store() as store:
        rows = build_rows(store)
    with _lock:
        _cached = (now, rows)
    return rows


def reset() -> None:
    """Forget the last answer (tests, and a change of memory provider)."""
    global _cached
    with _lock:
        _cached = None


__all__ = [
    "build_rows",
    "nav_rows",
    "reset",
    "session_step",
    "unfinished_prompts",
]
