"""A harness run's tool steps, whichever shape its harness reports them in.

Claude Code, Codex and MemAgent name a call ``id`` and answer it with
``tool_use_id`` and ``content``. pi and Droid use ``call_id`` and ``text``;
Hermes names only the tool. The trace view and the Memory tab read all three.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from memorizz.ui.harness_memory_view import lookups

pytestmark = pytest.mark.unit


def test_the_trace_view_pairs_every_harness_shape_of_call_and_result():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required to run the trace view's script")
    result = subprocess.run(
        [node, "tests/browser/harness_trajectory.cjs"],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "9 checks passed" in result.stdout


def _lookup(call: dict, result: dict) -> dict:
    events = [
        {"sequence": 1, "type": "tool_call", "data": call},
        {"sequence": 2, "type": "tool_result", "data": result},
    ]
    (found,) = lookups(events)
    return found


def test_the_memory_tab_reads_a_lookup_answered_by_id_and_content():
    found = _lookup(
        {"id": "toolu_1", "name": "mcp__memorizz__memorizz_search_memories"},
        {"tool_use_id": "toolu_1", "content": '{"count": 2}', "is_error": False},
    )
    assert (found["outcome"], found["found"]) == ("ok", 2)


def test_the_memory_tab_reads_a_lookup_answered_by_call_id_and_text():
    """pi's and Droid's shape: before the fix the lookup showed no outcome."""
    found = _lookup(
        {"call_id": "toolu_2", "name": "mcp__memorizz__memorizz_search_memories"},
        {"call_id": "toolu_2", "text": '{"memories": []}', "is_error": False},
    )
    assert (found["outcome"], found["found"]) == ("nothing", 0)

    failed = _lookup(
        {"call_id": "toolu_3", "name": "mcp__memorizz__memorizz_get_memory"},
        {"call_id": "toolu_3", "text": "no such memory", "is_error": True},
    )
    assert (failed["outcome"], failed["message"]) == ("failed", "no such memory")
