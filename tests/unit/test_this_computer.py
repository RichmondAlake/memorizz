"""The drives of the computer an agent runs on, and who gets to read them."""

from __future__ import annotations

import io
import os
import shutil
import sys
import threading
from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from memorizz import capability_gaps, this_computer

pytestmark = pytest.mark.unit

Usage = namedtuple("Usage", "total used free")
BACKUP = Usage(4_000_000_000_000, 3_000_000_000_000, 1_000_000_000_000)
STARTUP = Usage(994_662_584_320, 0, 12_700_000_000)
QUESTION = "how much space is left on my external drive"


@pytest.fixture
def mac(monkeypatch):
    """A Mac with its startup disk and one USB drive called Backup."""
    usage = {"/": STARTUP, "/Volumes/Backup": BACKUP}
    real_listdir, real_realpath = os.listdir, os.path.realpath
    real_ismount, real_usage, real_statvfs = (
        os.path.ismount,
        shutil.disk_usage,
        os.statvfs,
    )
    # Only /Volumes is made up; the rest of the file system stays real.
    monkeypatch.setattr(
        os,
        "listdir",
        lambda path=".": (
            [".timemachine", "Backup", "Macintosh HD", "Not mounted"]
            if path == "/Volumes"
            else real_listdir(path)
        ),
    )
    monkeypatch.setattr(
        os.path,
        "realpath",
        lambda path, **options: (
            "/"
            if path == "/Volumes/Macintosh HD"
            else (
                path
                if str(path).startswith("/Volumes/")
                else real_realpath(path, **options)
            )
        ),
    )
    monkeypatch.setattr(
        os.path,
        "ismount",
        lambda path: (
            path == "/Volumes/Backup"
            if str(path).startswith("/Volumes/")
            else real_ismount(path)
        ),
    )
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda path: usage[path] if path in usage else real_usage(path),
    )
    monkeypatch.setattr(
        os,
        "statvfs",
        lambda path: (
            SimpleNamespace(f_frsize=4_096) if path in usage else real_statvfs(path)
        ),
    )
    monkeypatch.setattr(
        this_computer,
        "_mac_details",
        lambda path: (
            {"external": False, "format": "APFS"}
            if path == "/"
            else {"external": True, "connection": "USB", "format": "ExFAT"}
        ),
    )
    # Whatever this test runs on, the drives are the Mac's.
    monkeypatch.setattr(
        this_computer, "_mounts", lambda platform: this_computer._mac_mounts()
    )
    return usage


def test_sizes_read_the_way_finder_shows_them():
    assert this_computer.format_size(0) == "0 bytes"
    assert this_computer.format_size(999) == "999 bytes"
    assert this_computer.format_size(4_096) == "4.1 KB"
    assert this_computer.format_size(250_500_000_000) == "250.5 GB"
    assert this_computer.format_size(4_000_000_000_000) == "4.0 TB"


def test_a_mac_lists_its_startup_disk_and_each_mounted_drive(mac):
    rows = this_computer.drives("darwin")

    assert [row["name"] for row in rows] == ["Macintosh HD", "Backup"]
    backup = rows[1]
    assert backup == {
        "name": "Backup",
        "path": "/Volumes/Backup",
        "size": "4.0 TB",
        "used": "3.0 TB",
        "free": "1.0 TB",
        "percent_used": 75.0,
        "external": True,
        "connection": "USB",
        "format": "ExFAT",
    }
    text = this_computer.as_text(rows)
    assert (
        "Backup (/Volumes/Backup): 4.0 TB in total, 3.0 TB used, "
        "1.0 TB free (75.0% used) [external, USB, ExFAT]"
    ) in text
    assert "Macintosh HD (/)" in text and "[built-in, APFS]" in text


def test_free_space_of_one_block_is_flagged_not_reported_as_full(mac):
    # One block free on a drive that large is not a believable figure.
    mac["/Volumes/Backup"] = Usage(4_000_000_000_000, 3_999_999_995_904, 4_096)

    backup = this_computer.drives("darwin")[1]

    assert backup["free"] == "4.1 KB"
    assert "read it again in a minute" in backup["note"]
    assert "Note: Free space reads as a single block" in this_computer.as_text([backup])
    assert "note" not in this_computer.drives("darwin")[0]


def test_a_drive_that_cannot_be_read_or_never_answers_does_not_hold_the_turn(
    mac, monkeypatch
):
    release = threading.Event()

    def read(name, path, platform):
        if path == "/":
            raise PermissionError(13, "Permission denied")
        release.wait(5)
        return {}

    monkeypatch.setattr(this_computer, "_read", read)
    monkeypatch.setattr(this_computer, "_SECONDS_PER_DRIVE", 0.05)
    try:
        rows = this_computer.drives("darwin")
    finally:
        release.set()

    assert rows[0]["error"] == "could not be read: Permission denied"
    assert rows[1] == {
        "name": "Backup",
        "path": "/Volumes/Backup",
        "error": "did not answer",
    }
    assert "Backup (/Volumes/Backup): did not answer" in this_computer.as_text(rows)


def test_linux_lists_real_and_network_drives_once_each(monkeypatch):
    mounts = (
        "proc /proc proc rw 0 0\n"
        "/dev/nvme0n1p2 / ext4 rw 0 0\n"
        "/dev/nvme0n1p2 /var/lib/docker/btrfs ext4 rw 0 0\n"
        "tmpfs /run tmpfs rw 0 0\n"
        "/dev/loop3 /snap/core/1 squashfs ro 0 0\n"
        "/dev/sda1 /media/me/My\\040Passport exfat rw 0 0\n"
        "nas:/share /mnt/nas nfs4 rw 0 0\n"
    )
    monkeypatch.setattr(
        this_computer, "open", lambda *a, **k: io.StringIO(mounts), raising=False
    )
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(100e9, 40e9, 60e9))

    rows = this_computer.drives("linux")

    assert [(row["name"], row["path"]) for row in rows] == [
        ("System disk", "/"),
        ("My Passport", "/media/me/My Passport"),
        ("nas", "/mnt/nas"),
    ]
    assert rows[0]["free"] == "60.0 GB" and rows[0]["percent_used"] == 40.0


# --------------------------------------------------------------------------- #
# Who gets the tool
# --------------------------------------------------------------------------- #


def test_an_agent_reads_drives_only_when_its_host_says_so(mac):
    from memorizz import MemAgent

    agent = MemAgent(memory_provider=False, auto_register=False)
    try:
        # An agent may be answering strangers from a server.
        assert "list_drives" not in agent.tool_manager.list_tools()

        agent.with_this_computer(True)
        result, _ = agent.tool_manager.execute_tool("list_drives", {})
        assert result["ok"] is True
        assert [row["name"] for row in result["drives"]] == [
            "Macintosh HD",
            "Backup",
        ]
        metadata = agent.tool_manager.get_tool_metadata("list_drives")
        assert "disk space" in str(metadata)

        agent.with_this_computer(False)
        assert "list_drives" not in agent.tool_manager.list_tools()
    finally:
        agent.close()


def test_a_saved_copy_of_the_tool_is_replaced_by_the_real_one(mac):
    from memorizz import MemAgent

    agent = MemAgent(memory_provider=False, auto_register=False)
    try:
        # What a saved agent brings back: the tool's description, no code.
        agent.tool_manager.tools["list_drives"] = {
            "metadata": {"name": "list_drives"},
            "function": None,
            "type": "function",
        }
        agent.with_this_computer(True)
        assert agent.tool_manager.get_tool_callable("list_drives") is not None
    finally:
        agent.close()


@pytest.fixture
def cli(tmp_path, monkeypatch):
    from memorizz.cli import agent_factory, ollama_probe
    from memorizz.memory_provider import FileSystemConfig, FileSystemProvider

    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path))
    monkeypatch.setenv("MEMORIZZ_DEFAULT_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("MEMORIZZ_DEFAULT_LLM_MODEL", "default-model")
    for name in ("MEMORIZZ_BROWSER_CONTROL_PROVIDER", "OPENAI_API_KEY", "CI"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(Client=Mock()))
    monkeypatch.setattr("memorizz.llms.ollama._MODEL_PROFILES", {})
    monkeypatch.setattr(
        ollama_probe, "list_models", lambda *a, **k: ["default-model", "own-model"]
    )
    monkeypatch.setattr(agent_factory, "make_internet_provider", lambda: None)
    monkeypatch.setattr("memorizz.llms.model_lists.latest_models", lambda *a, **k: [])
    monkeypatch.setattr(
        "memorizz.memagent.managers.cache_manager.CacheManager._initialize_cache",
        lambda manager, *a, **k: setattr(manager, "cache_instance", object()),
    )
    provider = FileSystemProvider(FileSystemConfig(root_path=str(tmp_path / "memory")))
    return agent_factory, provider


def test_the_cli_agent_reads_drives_and_a_copy_loaded_elsewhere_does_not(cli):
    from memorizz import MemAgent

    agent_factory, provider = cli
    session = agent_factory.build_session_agent(memory_provider=provider)
    assert session.agent.tool_manager.get_tool_callable("list_drives") is not None
    session.agent.save()  # every turn saves

    # The same agent opened by a console, which may be serving someone else.
    elsewhere = MemAgent.load(session.agent.agent_id, memory_provider=provider)
    try:
        assert "list_drives" not in elsewhere.tool_manager.list_tools()
    finally:
        elsewhere.close()


def test_opening_someone_elses_agent_in_the_cli_does_not_save_the_tool_on_it(cli):
    from memorizz.cli import config as cfg

    agent_factory, provider = cli
    pirate = agent_factory.build_agent(
        provider, {"provider": "ollama", "model": "own-model"}, "Answer as a pirate."
    )
    pirate.save()
    before = provider.retrieve_memagent(pirate.agent_id).tools
    cfg.set_active_agent(pirate.agent_id)

    session = agent_factory.build_session_agent(memory_provider=provider)
    assert session.agent.agent_id == pirate.agent_id
    assert "list_drives" in session.agent.tool_manager.list_tools()
    session.agent.save()

    after = provider.retrieve_memagent(pirate.agent_id).tools
    assert [tool["name"] for tool in after] == [tool["name"] for tool in before]
    assert all(tool["name"] != "list_drives" for tool in after)


# --------------------------------------------------------------------------- #
# What an agent without the tool is told
# --------------------------------------------------------------------------- #

DRIVE_QUESTIONS = (
    QUESTION,
    "How much storage is on the expansion drive?",
    "is my hard drive full",
    "check disk space",
    "how much storage is free on my Mac",
    "how big is the usb drive i plugged in",
)
OTHER_QUESTIONS = (
    "how much storage does the Oracle free tier give",
    "how much space does my memory storage use",
    "what is the storage backend for this agent",
    "summarise my notes on storage classes in S3",
    "how does google drive pricing work",
    "drive to the airport at 5",
)


@pytest.mark.parametrize("question", DRIVE_QUESTIONS)
def test_a_drive_question_needs_desktop_control_only_without_the_tool(question):
    state = capability_gaps.capability_state(platform="darwin")

    assert "desktop" in capability_gaps.suggest(question, state)
    assert capability_gaps.suggest(question, state, tools=["list_drives"]) == []


@pytest.mark.parametrize("question", OTHER_QUESTIONS)
def test_storage_that_is_not_a_drive_is_left_alone(question):
    state = capability_gaps.capability_state(platform="darwin")

    assert "desktop" not in capability_gaps.suggest(question, state)


def test_other_desktop_requests_are_still_suggested_with_the_tool():
    state = capability_gaps.capability_state(platform="darwin")

    assert capability_gaps.suggest(
        "open the Notes app on my mac", state, tools=["list_drives"]
    ) == ["desktop"]
    # Only a Mac has desktop control to offer.
    assert (
        capability_gaps.suggest(
            QUESTION, capability_gaps.capability_state(platform="linux")
        )
        == []
    )


def test_the_agent_suggests_desktop_control_until_it_can_read_drives(monkeypatch, mac):
    from memorizz import MemAgent

    agent = MemAgent(memory_provider=False, auto_register=False)
    # Only a Mac has desktop control to suggest.
    monkeypatch.setattr(
        agent,
        "_capability_state",
        lambda: capability_gaps.capability_state(platform="darwin"),
    )
    try:
        emitted = []
        session = SimpleNamespace(
            emit=lambda kind, **payload: emitted.append((kind, payload))
        )
        rows = agent._suggest_capabilities(session, QUESTION)
        assert [row["id"] for row in rows] == ["desktop"]
        assert emitted == [("capability.suggested", {"capabilities": ["desktop"]})]

        agent.with_this_computer(True)
        assert agent._suggest_capabilities(session, QUESTION) == []
        assert len(emitted) == 1
    finally:
        agent.close()


def test_the_desktop_server_offers_the_same_reading(mac):
    pytest.importorskip("mcp")
    import asyncio

    from memorizz.desktop_control.server import create_desktop_mcp_server

    # No desktop backend: reading drives needs no permission from macOS.
    server = create_desktop_mcp_server(object())
    result = asyncio.run(server.call_tool("list_drives", {}))

    assert "Backup (/Volumes/Backup): 4.0 TB in total" in str(result)
    assert "1.0 TB free" in str(result)
