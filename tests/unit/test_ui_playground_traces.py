# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Tests for the Playground side-tab compact execution traces view."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from memorizz.enums import MemoryType  # noqa: E402
from memorizz.memagent import MemAgent  # noqa: E402
from memorizz.memory_provider import FileSystemConfig, FileSystemProvider  # noqa: E402
from memorizz.ui import state  # noqa: E402
from memorizz.ui.app import create_app  # noqa: E402

pytestmark = pytest.mark.unit


def _store_turn_bundle(
    provider: FileSystemProvider,
    *,
    agent_id: str,
    memory_id: str,
    turn_id: str,
    root_trace_id: str,
    started_at: str,
    model_name: str = "gpt-4o-mini",
    tool_name: str = "search_hotels",
    tool_failed: bool = False,
) -> None:
    events = [
        {
            "event_id": f"{turn_id}-start",
            "trace_kind": "turn_start",
            "span_id": f"{turn_id}-root",
            "status": "started",
            "timestamp": started_at,
            "duration_ms": 1450.0,
            "agent_id": agent_id,
            "memory_id": memory_id,
            "thread_id": f"thr-{memory_id}",
            "root_trace_id": root_trace_id,
            "turn_id": turn_id,
        },
        {
            "event_id": f"{turn_id}-mem",
            "trace_kind": "memory_retrieval",
            "span_id": f"{turn_id}-mem-span",
            "parent_span_id": f"{turn_id}-root",
            "status": "success",
            "timestamp": started_at,
            "offset_ms": 20.0,
            "duration_ms": 85.0,
            "memory_type": "conversation_memory",
            "retrieved_count": 4,
            "agent_id": agent_id,
            "memory_id": memory_id,
            "thread_id": f"thr-{memory_id}",
            "root_trace_id": root_trace_id,
            "turn_id": turn_id,
        },
        {
            "event_id": f"{turn_id}-model",
            "trace_kind": "model_result",
            "span_id": f"{turn_id}-model-span",
            "parent_span_id": f"{turn_id}-root",
            "status": "success",
            "timestamp": started_at,
            "offset_ms": 120.0,
            "duration_ms": 820.0,
            "provider": "openai",
            "model": model_name,
            "response_model": model_name,
            "iteration": 1,
            "input_tokens": 1200,
            "output_tokens": 240,
            "cached_tokens": 600,
            "agent_id": agent_id,
            "memory_id": memory_id,
            "thread_id": f"thr-{memory_id}",
            "root_trace_id": root_trace_id,
            "turn_id": turn_id,
        },
        {
            "event_id": f"{turn_id}-tool",
            "trace_kind": "tool_result",
            "span_id": f"{turn_id}-tool-span",
            "parent_span_id": f"{turn_id}-root",
            "status": "error" if tool_failed else "success",
            "timestamp": started_at,
            "offset_ms": 960.0,
            "duration_ms": 340.0,
            "logical_tool_name": tool_name,
            "tool_name": tool_name,
            "error_code": "timeout" if tool_failed else None,
            "error_message": "Upstream timeout contacting hotel API"
            if tool_failed
            else None,
            "content": "SECRET BEARER sk-live-1234567890abcdef",
            "agent_id": agent_id,
            "memory_id": memory_id,
            "thread_id": f"thr-{memory_id}",
            "root_trace_id": root_trace_id,
            "turn_id": turn_id,
        },
        {
            "event_id": f"{turn_id}-end",
            "trace_kind": "turn_result",
            "span_id": f"{turn_id}-root",
            "status": "error" if tool_failed else "success",
            "timestamp": started_at,
            "duration_ms": 1450.0,
            "agent_id": agent_id,
            "memory_id": memory_id,
            "thread_id": f"thr-{memory_id}",
            "root_trace_id": root_trace_id,
            "turn_id": turn_id,
        },
    ]
    bundle = {
        "record_id": f"bundle-{turn_id}",
        "record_type": "observability_trace_bundle",
        "type": "trace_bundle",
        "version": 2,
        "agent_id": agent_id,
        "memory_id": memory_id,
        "thread_id": f"thr-{memory_id}",
        "root_trace_id": root_trace_id,
        "run_id": f"run-{turn_id}",
        "turn_id": turn_id,
        "timestamp": started_at,
        "events": events,
    }
    provider.store(
        {
            **bundle,
            "_id": bundle["record_id"],
            "content": bundle,
        },
        MemoryType.SHARED_MEMORY,
    )


@pytest.fixture()
def client_and_agent(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path / "home"))
    provider = FileSystemProvider(
        FileSystemConfig(root_path=tmp_path / "memory", embedding_provider=None)
    )
    agent = MemAgent(
        name="TraceScout",
        agent_id=f"scout-{tmp_path.name}",
        memory_provider=provider,
        memory_ids=["thread-a", "thread-b"],
        observability=True,
        auto_register=False,
    )
    agent.save()

    _store_turn_bundle(
        provider,
        agent_id=agent.agent_id,
        memory_id="thread-a",
        turn_id="turn-old",
        root_trace_id="root-old",
        started_at="2026-12-04T10:00:00Z",
        tool_name="search_hotels",
        tool_failed=False,
    )
    _store_turn_bundle(
        provider,
        agent_id=agent.agent_id,
        memory_id="thread-a",
        turn_id="turn-new",
        root_trace_id="root-new",
        started_at="2026-12-04T10:05:00Z",
        tool_name="book_hotel",
        tool_failed=True,
    )
    _store_turn_bundle(
        provider,
        agent_id=agent.agent_id,
        memory_id="thread-b",
        turn_id="turn-other",
        root_trace_id="root-other",
        started_at="2026-12-04T10:02:00Z",
        tool_name="weather_lookup",
        tool_failed=False,
    )

    with patch.dict(state._state, {"provider": provider}):
        client = TestClient(create_app(), follow_redirects=False)
        yield client, agent, provider


def test_playground_html_renders_traces_side_tab(client_and_agent):
    client, agent, _ = client_and_agent
    resp = client.get(f"/agents/{agent.agent_id}/playground")
    assert resp.status_code == 200
    html = resp.text
    assert 'id="pg-tab-traces"' in html
    assert 'id="pg-panel-traces"' in html
    assert 'id="pg-tr-timeline"' in html
    assert "playground-traces.js" in html


def test_a_turn_picked_in_the_traces_tab_is_shown_in_the_chat(client_and_agent):
    client, agent, _ = client_and_agent
    html = client.get(f"/agents/{agent.agent_id}/playground").text
    # The chat marks each message with its turn and offers the way to it.
    assert "function pgMarkTurn(" in html
    assert "window.pgShowTurnInChat = function(turn)" in html
    assert "pgMarkTurn(traceMessage, turnIds)" in html
    assert "pgMarkTurn(streamMessage.container, pgLiveTurn)" in html
    script = (
        Path(state.__file__).parent / "static" / "js" / "playground-traces.js"
    ).read_text()
    click = script[script.index("btn.title = 'Show this turn here and in the chat';") :]
    assert "window.pgShowTurnInChat(turn)" in click[: click.index("turnsEl.append")]
    # The tab loads when it is the one showing as the page opens.
    assert "if (isTabVisible()) refresh({ selectLatest: true });" in script


def test_the_inspector_has_a_divider_to_drag(client_and_agent):
    client, agent, _ = client_and_agent
    html = client.get(f"/agents/{agent.agent_id}/playground").text
    assert 'id="pg-inspector-resizer" role="separator"' in html
    assert 'aria-orientation="vertical"' in html
    assert "function initInspectorResize()" in html
    assert "inspectorWidth" in html
    css = (
        Path(state.__file__).parent / "static" / "css" / "playground.css"
    ).read_text()
    # The asked-for width gives way so the chat keeps its minimum.
    assert (
        "--inspector-w: clamp(300px, var(--inspector-pref), "
        "calc(100% - var(--rail-space) - var(--chat-min)));"
    ) in css
    assert "width: clamp(min(300px, 92vw), var(--inspector-pref), 92vw);" in css


def test_the_context_tab_shows_what_the_request_is_made_of(client_and_agent):
    client, agent, _ = client_and_agent
    html = client.get(f"/agents/{agent.agent_id}/playground").text
    panel = html[
        html.index('id="pg-panel-context"') : html.index('id="pg-panel-memory"')
    ]
    for part in ("system", "tools", "memory", "history"):
        assert f'class="pg-ctx-seg" data-part="{part}"' in panel
        assert f'data-ctx-tokens="{part}"' in panel
    # The parts the scripts write to are still there.
    for hook in (
        "data-context-navigator",
        "data-context-previous",
        "data-context-next",
        "data-context-position",
        "data-context-heading",
        "data-context-snapshot",
        "data-context-preview",
        'id="context-window-count"',
        'id="context-conversation-container"',
        'id="full-system-prompt-details"',
    ):
        assert hook in panel
    assert "function pgRenderContextBudget(budget)" in html


def test_playground_compact_traces_thread_and_agent_scopes(client_and_agent):
    client, agent, _ = client_and_agent
    url = f"/api/agents/{agent.agent_id}/playground/traces"

    # Thread scope returns only thread-a turns, newest first
    resp = client.get(url, params={"memory_id": "thread-a", "scope": "thread"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["scope"] == "thread"
    assert data["memory_id"] == "thread-a"
    assert data["observability_enabled"] is True
    assert data["summary"]["turn_count"] == 2
    assert data["summary"]["failed_turns"] == 1
    assert data["summary"]["total_tokens"] == 2880
    assert data["summary"]["cached_tokens"] == 1200

    turns = data["turns"]
    assert [t["turn_id"] for t in turns] == ["turn-new", "turn-old"]

    latest = turns[0]
    assert latest["status"] == "error"
    assert latest["failed"] >= 1
    assert "gpt-4o-mini" in latest["models"]
    assert "book_hotel" in latest["tools"]
    assert latest["tokens"]["total"] == 1440
    assert latest["tokens"]["cached"] == 600
    assert len(latest["rows"]) >= 3
    assert latest["trace_url"].startswith("/traces?")
    assert "turn_id=turn-new" in latest["trace_url"]
    # Secrets in content must not leak into compact span metadata
    assert "sk-live-1234567890abcdef" not in resp.text

    # Agent scope returns all 3 turns across both threads, newest first
    all_resp = client.get(url, params={"memory_id": "thread-a", "scope": "agent"})
    assert all_resp.status_code == 200
    all_data = all_resp.json()
    assert all_data["scope"] == "agent"
    assert [t["turn_id"] for t in all_data["turns"]] == [
        "turn-new",
        "turn-other",
        "turn-old",
    ]

    # Unknown agent returns 404
    assert client.get("/api/agents/nonexistent/playground/traces").status_code == 404


def test_playground_compact_traces_works_in_read_only_mode(
    client_and_agent, monkeypatch
):
    client, agent, _ = client_and_agent
    monkeypatch.setenv("MEMORIZZ_UI_READ_ONLY", "1")
    resp = client.get(
        f"/api/agents/{agent.agent_id}/playground/traces",
        params={"memory_id": "thread-a", "scope": "thread"},
    )
    assert resp.status_code == 200
    assert resp.json()["summary"]["turn_count"] == 2
