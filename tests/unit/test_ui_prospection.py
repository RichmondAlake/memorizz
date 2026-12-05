# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Playground UI routes, badges, and API tests for MemoRizz Prospection."""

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
from memorizz.ui.routers import prospection as routes  # noqa: E402
from tests.unit.test_prospection import (  # noqa: E402
    QUIET_SCRIPT,
    ScriptedModel,
    calls,
    hold_room,
    propose_script,
    search_hotels,
)

pytestmark = pytest.mark.unit


@pytest.fixture()
def page(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path / "home"))
    provider = FileSystemProvider(
        FileSystemConfig(root_path=tmp_path / "memory", embedding_provider=None)
    )
    model = ScriptedModel()
    agent = MemAgent(
        name="Ada",
        agent_id=f"ada-{tmp_path.name}",
        model=model,
        memory_provider=provider,
        memory_ids=["trip"],
        tools=[search_hotels, hold_room],
        auto_register=False,
    )
    agent.save()
    for second, (role, text) in enumerate(
        (
            (
                "user",
                "I fly to Tokyo on Wednesday and need three hotel options under $250.",
            ),
            ("assistant", "Noted. I will track your Tokyo trip deadline."),
        )
    ):
        provider.store(
            {
                "memory_id": "trip",
                "thread_id": "t1",
                "role": role,
                "content": text,
                "agent_id": agent.agent_id,
                "timestamp": f"2026-12-04T10:00:0{second}+00:00",
            },
            MemoryType.CONVERSATION_MEMORY,
        )

    def live(agent_id, record):
        agent.with_prospection(routes._policy_of(record))
        return agent

    routes._agents.clear()
    monkeypatch.setattr(routes, "_live_agent", live)
    with patch.dict(state._state, {"provider": provider}):
        client = TestClient(create_app(), follow_redirects=False)
        yield client, f"/api/agents/{agent.agent_id}/prospection", model, agent


def test_prospection_starts_off_and_saves_configuration(page):
    client, base, _, agent = page

    initial = client.get(base).json()
    assert initial["enabled"] is False
    assert initial["level"] == "off"
    assert initial["tick_mode"] == "event"

    cfg = client.post(
        base,
        json={"level": "medium", "tick_mode": "clock", "scan": True, "shadow": False},
    ).json()
    assert (cfg["enabled"], cfg["level"], cfg["tick_mode"], cfg["scan"]) == (
        True,
        "medium",
        "clock",
        True,
    )
    saved = agent.memory_provider.retrieve_memagent(agent.agent_id).prospection
    assert (
        saved["level"] == "medium"
        and saved["tick_mode"] == "clock"
        and saved["scan_tools"] == ["*"]
    )

    # Shadow mode toggle
    shadow = client.post(base, json={"shadow": True}).json()
    assert shadow["shadow"] is True and shadow["label"] == "shadow"

    # Turn off
    off = client.post(base, json={"level": "off"}).json()
    assert off["enabled"] is False
    assert agent.memory_provider.retrieve_memagent(agent.agent_id).prospection is None

    # Invalid settings rejected with 400; unknown agent returns 404
    assert client.post(base, json={"level": "extreme"}).status_code == 400
    assert (
        client.post(
            base, json={"level": "high", "auto_run_max_risk_tier": 2}
        ).status_code
        == 400
    )
    assert client.get("/api/agents/nobody/prospection").status_code == 404


def test_prospection_prospect_lifecycle_accept_defer_dismiss_outcome_metrics(page):
    client, base, model, _ = page
    assert (
        client.post(base + "/prospects", json={"memory_id": "trip"}).json()["status"]
        == "disabled"
    )

    client.post(base, json={"level": "low"})
    model.then(*propose_script(tools=["search_hotels"]))
    res = client.post(base + "/prospects", json={"memory_id": "trip"}).json()
    assert res["status"] == "ready"
    (prospect,) = res["prospects"]
    pid = prospect["prospect_id"]
    assert prospect["status"] == "proposed"
    assert prospect["risk_tier"] == 0
    assert prospect["proposed_action"]["tools"] == ["search_hotels"]
    assert len(prospect["source_memory_ids"]) >= 1

    # Defer
    deferred = client.post(f"{base}/prospects/{pid}/defer", json={"hours": 48}).json()
    assert deferred["prospect"]["status"] == "deferred"

    # Accept (record-only, page sends via chat)
    accepted = client.post(f"{base}/prospects/{pid}/accept", json={"run": False}).json()
    assert accepted["prospect"]["status"] == "accepted"
    assert client.post(f"{base}/prospects/{pid}/accept", json={}).status_code == 409

    # Outcome feedback updates metrics
    rated = client.post(
        f"{base}/prospects/{pid}/outcome", json={"outcome": "useful"}
    ).json()
    assert rated["prospect"]["outcome"] == "useful"
    metrics = client.get(base + "/metrics").json()
    assert metrics["by_outcome"]["useful"] == 1
    assert metrics["usefulness_rate"] == 1.0

    # Validation errors
    assert (
        client.post(
            f"{base}/prospects/{pid}/outcome", json={"outcome": "invalid"}
        ).status_code
        == 400
    )
    assert client.post(f"{base}/prospects/unknown/dismiss", json={}).status_code == 404
    assert client.post(f"{base}/prospects/{pid}/explode", json={}).status_code == 404


def test_snooze_wake_on_level_change_and_validation(page):
    client, base, model, _ = page
    client.post(base, json={"level": "low"})
    model.then(*propose_script(tools=["search_hotels"]))
    pid = client.post(base + "/prospects", json={"memory_id": "trip"}).json()[
        "prospects"
    ][0]["prospect_id"]

    assert (
        client.post(f"{base}/prospects/{pid}/snooze", json={"seconds": 600}).status_code
        == 200
    )
    assert client.get(base).json()["snoozed_until"] is not None
    assert (
        client.post(
            base + "/prospects", json={"memory_id": "trip", "force": True}
        ).json()["status"]
        == "snoozed"
    )

    # Changing level wakes snooze
    woken = client.post(base, json={"level": "medium"}).json()
    assert woken["snoozed_until"] is None

    # Bad snooze values rejected
    assert client.post(f"{base}/prospects/missing/snooze", json={}).status_code == 404
    assert (
        client.post(
            f"{base}/prospects/{pid}/snooze", json={"seconds": "abc"}
        ).status_code
        == 400
    )
    assert client.post(f"{base}/snooze", json={"seconds": -1}).status_code == 400


def test_medium_auto_runs_tier0_and_reconciles_approvals(page):
    client, base, model, agent = page
    client.post(base, json={"level": "medium"})
    model.then(
        *propose_script(tools=["search_hotels"]),
        calls(("hold_room", {"hotel": "Park Shinjuku"})),
        "unused",
    )

    acted = client.post(base + "/prospects", json={"memory_id": "trip"}).json()
    assert acted["status"] == "acted"
    prospect = acted["prospects"][0]
    assert prospect["status"] == "awaiting_approval"
    assert prospect["proposal_id"]

    # Rejecting the proposal reconciles on GET
    agent.reject(prospect["proposal_id"], approver_id="tester", reason="No")
    refreshed = client.get(base).json()
    assert refreshed["recent"][0]["status"] == "rejected"


def test_quiet_and_legacy_proactive_alias_routes(page):
    client, base, model, agent = page
    legacy_base = f"/api/agents/{agent.agent_id}/proactive"
    client.post(legacy_base, json={"level": "low"})
    model.then(*QUIET_SCRIPT)
    res = client.post(legacy_base + "/suggestions", json={"memory_id": "trip"}).json()
    assert res["status"] == "quiet" and res["suggestions"] == []


def test_prospection_badge_in_agents_list_and_playground_html(page):
    client, base, _, agent = page
    playground = f"/agents/{agent.agent_id}/playground"
    prospection_page = f"/agents/{agent.agent_id}/prospection"

    assert "fleet-prospection" not in client.get("/agents").text
    html = client.get(playground).text
    chip = html.split('id="pg-prospection-chip"')[1].split("</button>")[0]
    assert " hidden" in chip and "Prospection ·" not in chip
    assert 'id="pg-prospection-fact"' in html
    assert 'id="pg-prospection-tick"' in html
    assert 'id="pg-prospection-shadow"' in html
    assert 'id="pg-tab-prospection"' in html
    assert 'id="pg-panel-prospection"' in html
    assert 'id="context-prospects-container"' in html
    assert prospection_page in html

    assert client.post(base, json={"level": "medium"}).status_code == 200
    listing = client.get("/agents").text
    pill = listing.split("fleet-prospection")[1].split("</a>")[0]
    assert pill.endswith("Prospection · Medium")
    assert prospection_page in pill

    chip = (
        client.get(playground)
        .text.split('id="pg-prospection-chip"')[1]
        .split("</button>")[0]
    )
    assert " hidden" not in chip and chip.endswith("Prospection · Medium")
    assert 'data-level="medium"' in chip

    client.post(base, json={"level": "off"})
    assert "fleet-prospection" not in client.get("/agents").text


def test_agent_prospection_page_renders_and_respects_read_only(page, monkeypatch):
    client, base, model, agent = page
    prospection_page = f"/agents/{agent.agent_id}/prospection"

    resp = client.get(prospection_page)
    assert resp.status_code == 200
    html = resp.text
    assert 'id="prosp-root"' in html
    assert 'data-read-only="0"' in html
    assert 'id="prosp-policy-form"' in html
    assert 'id="prosp-queue"' in html
    assert 'id="prosp-seed-table"' in html
    assert 'id="prosp-caps"' in html
    assert "agent-prospection.js" in html
    assert "agent-prospection.css" in html

    # Create a prospect before entering read-only mode
    client.post(base, json={"level": "low"})
    model.then(*propose_script(tools=["search_hotels"]))
    assert (
        client.post(base + "/prospects", json={"memory_id": "trip"}).status_code == 200
    )

    # Read-only mode: page renders with data-read-only="1", GET endpoints stay 200, DELETE returns 403
    monkeypatch.setenv("MEMORIZZ_UI_READ_ONLY", "1")
    ro_resp = client.get(prospection_page)
    assert ro_resp.status_code == 200
    assert 'data-read-only="1"' in ro_resp.text
    assert client.get(base).status_code == 200
    assert client.get(base + "/prospects").status_code == 200
    assert client.get(base + "/metrics").status_code == 200
    assert client.delete(base + "/prospects").status_code == 403


def test_prospection_list_filter_capabilities_full_policy_and_forget(page):
    client, base, model, agent = page

    # Capabilities endpoint exposes agent tools with deterministic tiers
    caps = client.get(base + "/capabilities?memory_id=trip").json()
    tool_tiers = {t["name"]: t["risk_tier"] for t in caps["tools"]}
    assert tool_tiers["search_hotels"] == 0
    assert tool_tiers["hold_room"] == 1

    # Full policy save roundtrip
    cfg = client.post(
        base,
        json={
            "level": "medium",
            "tick_mode": "clock",
            "clock_interval_minutes": 45,
            "event_triggers": ["turn_end", "compaction"],
            "token_budget_per_day": 32000,
            "adaptive_budget": True,
            "min_score": 0.4,
            "top_k_to_main_thread": 4,
            "max_seeds_per_pass": 5,
            "default_expiry_hours": 96,
            "daily_evaluations": 30,
            "daily_actions": 8,
            "cooldown_seconds": 60,
            "auto_after": 2,
            "surface_to_main_thread": True,
            "allow_external_actions": True,
            "scan": True,
            "predict": False,
        },
    ).json()
    assert cfg["clock_interval_minutes"] == 45
    assert cfg["event_triggers"] == ["turn_end", "compaction"]
    assert cfg["token_budget_per_day"] == 32000
    assert cfg["min_score"] == 0.4
    assert cfg["top_k_to_main_thread"] == 4
    assert cfg["max_seeds_per_pass"] == 5
    assert cfg["default_expiry_hours"] == 96
    assert cfg["daily_evaluations"] == 30
    assert cfg["daily_actions"] == 8
    assert cfg["cooldown_seconds"] == 60
    assert cfg["auto_after"] == 2
    assert cfg["allow_external_actions"] is True

    # Run a low-level pass to produce a proposed prospect
    client.post(base, json={"level": "low"})
    model.then(*propose_script(tools=["search_hotels"]))
    run_res = client.post(base + "/prospects", json={"memory_id": "trip"}).json()
    assert run_res["status"] == "ready"
    pid = run_res["prospects"][0]["prospect_id"]

    # List & filter prospects
    all_items = client.get(base + "/prospects").json()
    assert all_items["total"] == 1
    assert all_items["prospects"][0]["prospect_id"] == pid

    proposed_only = client.get(
        base + "/prospects?status=proposed&memory_id=trip"
    ).json()
    assert proposed_only["total"] == 1
    rejected_only = client.get(base + "/prospects?status=rejected").json()
    assert rejected_only["total"] == 0
    expired_only = client.get(base + "/prospects?status=expired_or_stale").json()
    assert expired_only["total"] == 0

    # Playground thread JSON includes prospects_memory for the Memory tab
    thread_payload = client.get(
        f"/agents/{agent.agent_id}/playground/thread?memory_id=trip"
    ).json()
    assert len(thread_payload["prospects_memory"]) == 1
    assert thread_payload["prospects_memory"][0]["prospect_id"] == pid

    # DELETE forgets stored prospects
    cleared = client.delete(base + "/prospects").json()
    assert cleared["ok"] is True
    assert client.get(base + "/prospects").json()["total"] == 0


def test_agent_create_and_edit_form_prospection_roundtrip(page):
    client, _, _, agent = page
    provider = agent.memory_provider

    # New agent form renders Prospection section
    new_html = client.get("/agents/new").text
    assert 'id="prospection-settings"' in new_html
    assert 'name="prospection_form"' in new_html
    assert 'name="prospection_level"' in new_html

    # Create agent with Prospection enabled
    create_resp = client.post(
        "/agents/new",
        data={
            "name": "Scout",
            "instruction": "Track upcoming trips.",
            "prospection_form": "1",
            "prospection_level": "medium",
            "prospection_tick_mode": "clock",
            "prospection_clock_interval_minutes": "45",
            "prospection_token_budget_per_day": "40000",
            "prospection_adaptive_budget": "1",
            "prospection_min_score": "0.45",
            "prospection_top_k_to_main_thread": "4",
            "prospection_default_expiry_hours": "96",
            "prospection_surface_to_main_thread": "1",
            "prospection_scan": "1",
        },
    )
    assert create_resp.status_code == 302
    loc = create_resp.headers["location"]
    new_agent_id = loc.split("/agents/")[1].split("/")[0]
    created = provider.retrieve_memagent(new_agent_id)
    assert created.prospection is not None
    assert created.prospection["enabled"] is True
    assert created.prospection["level"] == "medium"
    assert created.prospection["tick_mode"] == "clock"
    assert created.prospection["clock_interval_minutes"] == 45
    assert created.prospection["token_budget_per_day"] == 40000
    assert created.prospection["min_score"] == 0.45
    assert created.prospection["top_k_to_main_thread"] == 4
    assert created.prospection["default_expiry_hours"] == 96
    assert created.prospection["scan_tools"] == ["*"]

    # Edit form renders saved values and link to dedicated Prospection page
    edit_html = client.get(f"/agents/{new_agent_id}/edit").text
    assert f"/agents/{new_agent_id}/prospection" in edit_html
    assert 'value="40000"' in edit_html

    # Edit agent to high + async + shadow
    edit_resp = client.post(
        f"/agents/{new_agent_id}/edit",
        data={
            "name": "Scout",
            "instruction": "Track upcoming trips.",
            "prospection_form": "1",
            "prospection_level": "high",
            "prospection_tick_mode": "async",
            "prospection_shadow": "1",
            "prospection_surface_to_main_thread": "1",
            "prospection_adaptive_budget": "1",
        },
    )
    assert edit_resp.status_code == 302
    updated = provider.retrieve_memagent(new_agent_id)
    assert updated.prospection["level"] == "high"
    assert updated.prospection["tick_mode"] == "async"
    assert updated.prospection["shadow"] is True

    # Turn off via edit form
    off_resp = client.post(
        f"/agents/{new_agent_id}/edit",
        data={
            "name": "Scout",
            "instruction": "Track upcoming trips.",
            "prospection_form": "1",
            "prospection_level": "off",
        },
    )
    assert off_resp.status_code == 302
    disabled = provider.retrieve_memagent(new_agent_id)
    assert disabled.prospection is None


def test_prospection_badge_helper_and_legacy_alias():
    from memorizz.ui.helpers import proactive_badge, prospection_badge

    assert prospection_badge({"prospection": None})["enabled"] is False
    assert prospection_badge({})["label"] == ""
    assert prospection_badge({"prospection": True})["label"] == "Prospection · Low"
    assert (
        prospection_badge({"proactive": {"enabled": True, "level": "high"}})["label"]
        == "Prospection · High"
    )
    assert (
        proactive_badge({"prospection": {"level": "medium", "shadow": True}})["label"]
        == "Prospection · Shadow"
    )
    assert prospection_badge({"prospection": {"level": "reckless"}})["enabled"] is False
