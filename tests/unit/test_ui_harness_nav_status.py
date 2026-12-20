# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""The sidebar's harness rows: a step while a harness works, its last reply
otherwise, and the marks that turn a row green until its reply is read."""

import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from memorizz.memory_provider import FileSystemConfig, FileSystemProvider
from memorizz.metaharness.agent_sessions import session_run_id
from memorizz.metaharness.models import (
    HarnessEvent,
    HarnessEventType,
    HarnessResult,
    HarnessRun,
    HarnessStatus,
)
from memorizz.metaharness.store import SQLiteHarnessRunStore
from memorizz.ui import harness_status, state
from memorizz.ui.app import create_app

pytestmark = pytest.mark.unit

UI = Path(__file__).resolve().parents[2] / "src" / "memorizz" / "ui"
NOW = 1_800_000_000.0


def _run(
    run_id,
    *,
    harness="codex",
    status="succeeded",
    answer="All done.",
    workspace="/work/shop",
    metadata=None,
    updated="2026-12-20T10:00:00+00:00",
    error=None,
):
    task = {
        "task": "Fix the failing test",
        "workspace": workspace,
        "harness": harness,
        "metadata": dict(metadata or {}),
    }
    result = None
    if status not in {"running", "queued", "pending_approval"}:
        result = HarnessResult(
            run_id=run_id,
            harness=harness,
            status=HarnessStatus(status),
            final_response=answer,
            error=error,
        ).to_dict()
    return HarnessRun(
        run_id=run_id,
        task=task,
        status=HarnessStatus(status),
        harness=harness,
        created_at="2026-12-20T09:00:00+00:00",
        started_at="2026-12-20T09:00:00+00:00",
        updated_at=updated,
        finished_at=updated if result else None,
        result=result,
    )


@pytest.fixture()
def store(tmp_path):
    runs = SQLiteHarnessRunStore(tmp_path / "runs.sqlite3")
    harness_status.reset()
    yield runs
    harness_status.reset()
    runs.close()


def _rows(store, tmp_path, **options):
    return harness_status.build_rows(
        store, sessions_dir=tmp_path / "plugin-sessions", now=NOW, **options
    )


def _prompt(tmp_path, session_id, log, *, age=5.0, prompt="Do the thing"):
    folder = tmp_path / "plugin-sessions"
    folder.mkdir(exist_ok=True)
    path = folder / f"{session_id}.prompt.json"
    path.write_text(
        json.dumps(
            {
                "session_id": session_id,
                "transcript_path": str(log),
                "cwd": "/work/shop",
                "prompt": prompt,
            }
        )
    )
    os.utime(path, (NOW - age, NOW - age))
    if Path(log).exists():
        os.utime(log, (NOW - age, NOW - age))
    return path


def _plugin_run(store, session_id, log, **options):
    run_id = session_run_id("claude-code", session_id)
    run = _run(
        run_id,
        harness="claude-code",
        metadata={
            "source": "plugin",
            "session_id": session_id,
            "session_log": str(log),
        },
        **options,
    )
    store.replace(run, [])
    return run_id


def test_a_finished_run_shows_its_last_reply_and_where_to_read_it(store, tmp_path):
    store.create(_run("r1", answer="Fixed **the** test.\n\nAll 12 pass."))
    (row,) = _rows(store, tmp_path)
    assert row["name"] == "Codex · shop"
    assert row["state"] == "idle" and row["role"] == "assistant"
    assert row["text"] == "Fixed the test. All 12 pass."
    assert row["href"] == "/harnesses/chat?conversation=hxc-r1"
    assert row["key"] == "hxc-r1" and row["task"] == "Fix the failing test"
    assert row["at"] == pytest.approx(1797760800.0)


def test_a_conversation_is_one_row_and_a_delegate_is_none(store, tmp_path):
    store.create(
        _run("r1", answer="First answer.", updated="2026-12-20T10:00:00+00:00")
    )
    store.create(
        _run(
            "r2",
            answer="Second answer.",
            metadata={"conversation_id": "hxc-r1", "conversation_message": "And now?"},
            updated="2026-12-20T11:00:00+00:00",
        )
    )
    store.create(
        _run(
            "r3",
            answer="A delegate's share.",
            metadata={"parent_run_id": "r2"},
            updated="2026-12-20T12:00:00+00:00",
        )
    )
    (row,) = _rows(store, tmp_path)
    assert row["key"] == "hxc-r1" and row["run_id"] == "r2"
    assert row["text"] == "Second answer."
    assert row["task"] == "Fix the failing test"  # what the conversation began with


def test_a_working_run_shows_its_step_and_comes_first(store, tmp_path):
    store.create(_run("done", updated="2026-12-20T13:00:00+00:00"))
    store.create(_run("busy", status="running", updated="2026-12-20T09:30:00+00:00"))
    store.append_event(
        HarnessEvent("busy", HarnessEventType.MESSAGE, {"role": "user", "text": "go"})
    )
    store.append_event(
        HarnessEvent("busy", HarnessEventType.TOOL_CALL, {"name": "read_file"})
    )
    store.create(
        _run("ask", status="pending_approval", updated="2026-12-20T08:00:00+00:00")
    )
    rows = _rows(store, tmp_path)
    assert [row["run_id"] for row in rows] == ["busy", "ask", "done"]
    assert rows[0]["state"] == "running" and rows[0]["text"] == "Running read_file"
    assert rows[0]["role"] is None  # a step is not a reply to read
    assert rows[1]["state"] == "waiting" and rows[1]["text"] == "Needs approval"


def test_a_failed_run_says_so(store, tmp_path):
    store.create(_run("r1", status="failed", answer="", error="The model refused."))
    (row,) = _rows(store, tmp_path)
    assert row["failed"] is True
    assert row["text"] == "Failed: The model refused."


def test_only_the_newest_rows_are_kept(store, tmp_path):
    for index in range(9):
        store.create(_run(f"r{index}", updated=f"2026-12-20T1{index}:00:00+00:00"))
    rows = _rows(store, tmp_path)
    assert [row["run_id"] for row in rows] == [f"r{i}" for i in (8, 7, 6, 5, 4, 3)]


def test_a_plugin_session_mid_turn_shows_the_step_from_its_log(store, tmp_path):
    log = tmp_path / "session.jsonl"
    rows = [
        {"type": "user", "message": {"content": "Do the thing"}},
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "Looking."},
                    {"type": "tool_use", "name": "Bash", "input": {}},
                ]
            },
        },
    ]
    log.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    run_id = _plugin_run(store, "s1", log, answer="The earlier answer.")
    assert _rows(store, tmp_path)[0]["text"] == "The earlier answer."

    _prompt(tmp_path, "s1", log)
    (row,) = _rows(store, tmp_path)
    assert row["run_id"] == run_id and row["name"] == "Claude Code · shop"
    assert row["state"] == "running" and row["text"] == "Running Bash"
    assert row["href"] == f"/harnesses/runs/{run_id}"

    # The tool answered: the model is thinking again.
    with log.open("a") as handle:
        handle.write(
            json.dumps(
                {
                    "type": "user",
                    "message": {"content": [{"type": "tool_result", "content": "ok"}]},
                }
            )
            + "\n"
        )
    os.utime(log, (NOW - 1, NOW - 1))
    assert _rows(store, tmp_path)[0]["text"] == "Thinking"


def test_a_stopped_or_abandoned_turn_is_not_shown_as_working(store, tmp_path):
    log = tmp_path / "session.jsonl"
    log.write_text(
        json.dumps(
            {
                "type": "assistant",
                "message": {"content": [{"type": "tool_use", "name": "Bash"}]},
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "user",
                "message": {
                    "content": [
                        {"type": "text", "text": "[Request interrupted by user]"}
                    ]
                },
            }
        )
        + "\n"
    )
    _plugin_run(store, "s1", log, answer="The earlier answer.")
    _prompt(tmp_path, "s1", log)
    (row,) = _rows(store, tmp_path)
    assert row["state"] == "idle" and row["text"] == "The earlier answer."

    # Nothing written for a long while: the session was closed mid-turn.
    log.write_text(
        json.dumps(
            {
                "type": "assistant",
                "message": {"content": [{"type": "tool_use", "name": "Bash"}]},
            }
        )
        + "\n"
    )
    _prompt(tmp_path, "s1", log, age=harness_status.QUIET_AFTER + 60)
    (row,) = _rows(store, tmp_path)
    assert row["state"] == "idle"


def test_a_session_on_its_first_turn_has_a_row_before_anything_is_recorded(
    store, tmp_path
):
    log = tmp_path / "rollout-2026-12-20-abc.jsonl"
    log.write_text(
        json.dumps(
            {
                "type": "response_item",
                "payload": {"type": "function_call", "name": "shell"},
            }
        )
        + "\n"
    )
    _prompt(tmp_path, "abc", log, prompt="Tidy the README")
    (row,) = _rows(store, tmp_path)
    assert row["name"] == "Codex · shop" and row["task"] == "Tidy the README"
    assert row["state"] == "running" and row["text"] == "Running shell"
    assert row["href"] == "/harnesses"
    assert row["run_id"] == session_run_id("codex", "abc")


def test_a_slash_command_wrapper_is_not_shown_as_the_task(store, tmp_path):
    run = _run("r1")
    run.task[
        "task"
    ] = "<command-name>/model</command-name>\n<command-args></command-args>"
    store.create(run)
    assert _rows(store, tmp_path)[0]["task"] == ""


@pytest.fixture()
def client(tmp_path, store):
    provider = FileSystemProvider(
        FileSystemConfig(root_path=tmp_path / "memory", lazy_vector_indexes=True)
    )

    class Service:
        run_store = store

    with patch.dict(
        state._state,
        {
            "provider": provider,
            "provider_type": "filesystem",
            "connection_info": {},
            "read_only": False,
            "meta_harness": Service(),
        },
    ), patch.object(harness_status, "_sessions_dir", lambda: tmp_path / "none"):
        with TestClient(create_app()) as test_client:
            yield test_client
    provider.close()


def test_the_route_serves_the_rows_and_reuses_them_briefly(client, store):
    store.create(_run("r1"))
    first = client.get("/api/nav/harness-status")
    assert first.status_code == 200
    assert first.headers["cache-control"] == "no-store"
    assert [row["run_id"] for row in first.json()["harnesses"]] == ["r1"]

    store.create(_run("r2", updated="2026-12-20T11:00:00+00:00"))
    assert len(client.get("/api/nav/harness-status").json()["harnesses"]) == 1
    harness_status.reset()
    assert len(client.get("/api/nav/harness-status").json()["harnesses"]) == 2


def test_nothing_is_served_before_a_store_is_connected(tmp_path):
    with patch.dict(state._state, {"provider": None}):
        with TestClient(create_app()) as test_client:
            assert test_client.get("/api/nav/harness-status").json() == {
                "harnesses": []
            }


def test_the_sidebar_has_a_place_for_harness_rows(client):
    page = client.get("/agents").text
    assert "data-nav-harnesses" in page and "data-nav-harness-list" in page
    assert 'data-nav-href="/harnesses"' in page


def test_the_script_marks_replies_unread_until_their_page_is_open():
    script = (UI / "static" / "js" / "app.js").read_text()
    marks = script[script.index("function navReadMarks(") :]
    marks = marks[: marks.index("function navAge(")]
    # Only an agent's or a harness's own reply can be unread, and only one
    # newer than the last read there (or than when tracking began).
    assert 'status.role !== "assistant"' in marks
    assert "marks.seen[id] || marks.since" in marks
    agents = script[script.index("function initializeAgentNavStatus(") :]
    agents = agents[: agents.index("function initializeHarnessNavStatus(")]
    assert '"/agents/" + id + "/playground"' in agents
    assert "marks.read(id, status.at)" in agents
    harnesses = script[script.index("function initializeHarnessNavStatus(") :]
    assert '"/harnesses/runs/" + row.run_id' in harnesses
    assert "marks.read(row.key, row.at)" in harnesses
    styles = (UI / "static" / "css" / "shell.css").read_text()
    assert '.nav-agent-item[data-unread="true"] .nav-agent-dot' in styles
    assert "var(--accent-secondary)" in styles
