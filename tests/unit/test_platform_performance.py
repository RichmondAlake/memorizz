"""The console keeps answering while it works: page handlers off the event
loop, cached static files, slow requests and loop stalls logged, and the
observability reads indexed on Oracle."""

from __future__ import annotations

import ast
import asyncio
import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

pytestmark = pytest.mark.unit

SRC = Path(__file__).resolve().parents[2] / "src" / "memorizz"

#: GET handlers that stay ``async`` on purpose. The health check reads only
#: values in memory, and must answer even when every thread is busy.
ON_THE_LOOP = {"healthz"}


def _route_files():
    files = [SRC / "ui" / "app.py", *sorted((SRC / "ui" / "routers").glob("*.py"))]
    simuground = SRC / "simuground" / "router.py"
    if simuground.exists():  # git-ignored; present on the platform's machine
        files.append(simuground)
    return files


def _blocking_get_handlers(path: Path):
    """GET handlers written ``async def`` that never await: FastAPI runs them
    on the event loop, so their storage reads hold up every request."""
    tree = ast.parse(path.read_text())
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.AsyncFunctionDef):
            continue
        methods = {
            d.func.attr
            for d in node.decorator_list
            if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)
        }
        if methods != {"get"} or node.name in ON_THE_LOOP:
            continue
        inner = [n for n in ast.walk(node) if n is not node]
        if any(isinstance(n, ast.AsyncFunctionDef) for n in inner):
            continue  # a stream with its own async generator
        if not any(
            isinstance(n, (ast.Await, ast.AsyncFor, ast.AsyncWith)) for n in inner
        ):
            found.append(f"{path.name}:{node.lineno} {node.name}")
    return found


def test_no_get_handler_runs_synchronous_work_on_the_event_loop():
    blocking = [
        name for path in _route_files() for name in _blocking_get_handlers(path)
    ]

    assert blocking == [], (
        "Write these as plain `def` so FastAPI runs them in its thread pool: "
        + ", ".join(blocking)
    )


# ---- static files ----------------------------------------------------------


def _request(path="/static/js/app.js", **params):
    from starlette.datastructures import QueryParams

    return SimpleNamespace(
        query_params=QueryParams(params),
        method="GET",
        url=SimpleNamespace(path=path),
    )


def test_versioned_static_files_are_kept_for_a_day_and_others_revalidated():
    from memorizz.ui.app import _static_cache_control

    assert _static_cache_control(_request(v="12")) == "public, max-age=86400"
    assert _static_cache_control(_request()) == "no-cache"


def test_the_console_sends_the_cache_headers(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from memorizz.ui.app import create_app

    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path))
    client = TestClient(create_app())

    versioned = client.get("/static/js/app.js?v=3")
    plain = client.get("/static/js/app.js")

    assert versioned.status_code == 200
    assert versioned.headers["cache-control"] == "public, max-age=86400"
    assert plain.headers["cache-control"] == "no-cache"


# ---- slow requests and a blocked loop ------------------------------------------


def test_a_slow_request_is_logged_with_its_path_but_not_its_query(monkeypatch, caplog):
    from memorizz.ui.app import _log_if_slow

    monkeypatch.setenv("MEMORIZZ_UI_SLOW_REQUEST_MS", "50")
    request = _request("/agents/a/playground/thread", q="private words")

    with caplog.at_level(logging.WARNING, logger="memorizz.ui.app"):
        _log_if_slow(request, 200, time.perf_counter())  # fast: nothing
        _log_if_slow(request, 200, time.perf_counter() - 0.2)

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert "GET /agents/a/playground/thread -> 200" in messages[0]
    assert "private words" not in messages[0]


def test_the_slow_request_log_can_be_turned_off(monkeypatch, caplog):
    from memorizz.ui.app import _log_if_slow

    monkeypatch.setenv("MEMORIZZ_UI_SLOW_REQUEST_MS", "0")
    with caplog.at_level(logging.WARNING, logger="memorizz.ui.app"):
        _log_if_slow(_request(), 200, time.perf_counter() - 60)

    assert caplog.records == []


def test_a_blocked_event_loop_is_logged_with_what_blocked_it(monkeypatch, caplog):
    from memorizz.ui.app import _watch_event_loop

    monkeypatch.setenv("MEMORIZZ_UI_LOOP_STALL_S", "0.2")
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    stop = threading.Event()
    idents = {}

    def run_loop():
        idents["loop"] = threading.get_ident()
        asyncio.set_event_loop(loop)
        loop.call_soon(ready.set)
        loop.run_forever()

    def hold_the_loop():
        time.sleep(1.6)

    runner = threading.Thread(target=run_loop, daemon=True)
    runner.start()
    ready.wait(5)
    watcher = threading.Thread(
        target=_watch_event_loop, args=(loop, idents["loop"], stop), daemon=True
    )
    with caplog.at_level(logging.WARNING, logger="memorizz.ui.app"):
        watcher.start()
        time.sleep(0.3)
        loop.call_soon_threadsafe(hold_the_loop)
        time.sleep(2.5)
        stop.set()
        watcher.join(5)
    loop.call_soon_threadsafe(loop.stop)
    runner.join(5)
    loop.close()

    stalls = [
        r.getMessage() for r in caplog.records if "Event loop blocked" in r.getMessage()
    ]
    assert len(stalls) == 1
    assert "hold_the_loop" in stalls[0]


def test_the_console_widens_the_thread_pool_for_model_waits(monkeypatch):
    from memorizz.ui.app import _widen_default_executor

    monkeypatch.setenv("MEMORIZZ_UI_THREADS", "48")

    async def size():
        _widen_default_executor()
        loop = asyncio.get_running_loop()
        return (
            await loop.run_in_executor(None, lambda: threading.current_thread().name),
            loop._default_executor._max_workers,
        )

    name, workers = asyncio.run(size())
    assert name.startswith("memorizz-ui") and workers == 48


# ---- the observability indexes (Oracle) ----------------------------------------


def test_the_indexes_cover_the_expressions_the_query_filters_on():
    from memorizz.memory_provider.oracle.provider import OracleProvider

    specs = OracleProvider._observability_index_specs()
    record_type = OracleProvider._observability_json_value("record_type")

    assert specs["idx_shared_obs_memory"] == (
        f"{record_type}, {OracleProvider._observability_memory_expr()}"
    )
    assert specs["idx_shared_obs_agent"] == (
        f"{record_type}, {OracleProvider._observability_json_value('agent_id')}"
    )


class _Cursor:
    def __init__(self, failures=()):
        self.failures = list(failures)
        self.statements = []

    def execute(self, statement, binds=None):
        self.statements.append(statement)
        if self.failures:
            failure = self.failures.pop(0)
            if failure:
                raise RuntimeError(failure)

    def fetchall(self):
        return []


class _Conn:
    def commit(self):
        pass

    def rollback(self):
        pass


def _oracle():
    from memorizz.memory_provider.oracle.provider import OracleProvider

    provider = OracleProvider.__new__(OracleProvider)
    provider._get_table_name = lambda memory_type: "MZ.SHARED_MEMORY"
    return provider


def test_missing_indexes_are_built_online_and_existing_ones_left_alone():
    cursor = _Cursor()
    catalog = {"indexes": {"IDX_SHARED_OBS_AGENT"}}

    created = _oracle()._create_observability_indexes(cursor, _Conn(), catalog)

    assert created == ["idx_shared_obs_memory"]
    assert cursor.statements[0].startswith(
        "CREATE INDEX idx_shared_obs_memory ON MZ.SHARED_MEMORY ("
    )
    assert cursor.statements[0].endswith(" ONLINE")
    assert "IDX_SHARED_OBS_MEMORY" in catalog["indexes"]


def test_an_edition_without_online_builds_gets_a_plain_build():
    cursor = _Cursor(failures=["ORA-00439: feature not enabled: Online Index Build"])

    created = _oracle()._create_observability_indexes(
        cursor, _Conn(), {"indexes": {"IDX_SHARED_OBS_AGENT"}}
    )

    assert created == ["idx_shared_obs_memory"]
    assert not cursor.statements[1].endswith("ONLINE")


def test_an_index_that_cannot_be_built_is_logged_not_raised(caplog):
    cursor = _Cursor(failures=["ORA-01031: insufficient privileges"] * 2)

    with caplog.at_level(logging.WARNING):
        created = _oracle()._create_observability_indexes(
            cursor, _Conn(), {"indexes": set()}
        )

    assert created == []
    assert len(cursor.statements) == 2  # one try each, no plain retry
    assert "reads stay correct, only slower" in caplog.text


def test_a_conversations_trace_replays_are_read_by_the_conversation_alone(
    monkeypatch,
):
    import json

    from memorizz.ui.routers import playground

    asked = {}

    def query(memory_type, **kwargs):
        asked.update(kwargs)
        bundle = {"type": "trace_bundle", "memory_id": "m-1", "agent_id": "a-1"}
        other = {**bundle, "agent_id": "a-2"}
        return {
            "items": [
                {"content": json.dumps(bundle), "timestamp": "2026-12-05T10:00:00"},
                {"content": json.dumps(other), "timestamp": "2026-12-05T10:01:00"},
            ]
        }

    monkeypatch.setitem(
        playground._state,
        "provider",
        SimpleNamespace(query_observability_records=query),
    )

    rows = playground._load_thread_trace_bundles(agent_id="a-1", memory_id="m-1")

    assert asked["memory_ids"] == ["m-1"] and "agent_ids" not in asked
    assert len(rows) == 1  # the other agent's bundle is still left out


# ---- long text bound to a CLOB (python-oracledb 26, ORA-24816) ------------------


def test_long_text_is_bound_as_a_temporary_lob_and_short_text_keeps_the_clob_size():
    oracledb = pytest.importorskip("oracledb")
    from memorizz.memory_provider.oracle.binds import LOB_BIND_CHARS, bind_clobs

    made, sizes = [], {}

    class Connection:
        def createlob(self, kind, value):
            made.append((kind, len(value)))
            return SimpleNamespace(lob=value)

    cursor = SimpleNamespace(
        connection=Connection(), setinputsizes=lambda **kw: sizes.update(kw)
    )
    long_text = "x" * (LOB_BIND_CHARS + 1)
    values = {
        "memory_id": "m-1",
        "content": long_text,
        "expected": "short",
        "gone": None,
    }

    bound = bind_clobs(cursor, values, ("content", "expected", "gone", "absent"))

    assert made == [(oracledb.DB_TYPE_CLOB, LOB_BIND_CHARS + 1)]
    assert bound["content"].lob == long_text and bound["memory_id"] == "m-1"
    assert sizes == {"expected": oracledb.DB_TYPE_CLOB, "gone": oracledb.DB_TYPE_CLOB}
    assert values["content"] is long_text  # the caller's dict is left alone
