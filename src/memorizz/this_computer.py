# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""What an agent may read about the computer it runs on: its drives.

Names, sizes and free space only, never what is on a drive. The CLI gives its
agent the ``list_drives`` tool (the person asking sits at this computer), and
the desktop control server offers the same tool. An agent that answers other
people runs on a server whose drives are not theirs to see, so nothing here
is on unless a host turns it on.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

TOOL_NAME = "list_drives"

#: How long one drive may take to answer; a network drive that has gone away
#: would otherwise hold the turn.
_SECONDS_PER_DRIVE = 4.0
_NETWORK_FILE_SYSTEMS = frozenset(
    {"nfs", "nfs4", "cifs", "smb3", "smbfs", "afpfs", "fuse.sshfs"}
)


def format_size(size: float) -> str:
    """Bytes as a person reads them, in the decimal units Finder uses."""
    value = float(max(size, 0))
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if value < 1000 or unit == "TB":
            break
        value /= 1000
    if unit == "bytes":
        return f"{int(value)} bytes"
    return f"{value:.1f} {unit}"


def _mac_mounts() -> List[Tuple[str, str]]:
    found: List[Tuple[str, str]] = []
    startup = None
    try:
        entries = sorted(os.listdir("/Volumes"))
    except OSError:
        entries = []
    for entry in entries:
        if entry.startswith("."):
            continue
        path = os.path.join("/Volumes", entry)
        if os.path.realpath(path) == "/":
            startup = entry
        elif os.path.ismount(path):
            found.append((entry, path))
    return [(startup or "Startup disk", "/")] + found


def _linux_mounts() -> List[Tuple[str, str]]:
    found: List[Tuple[str, str]] = []
    seen = set()
    try:
        with open("/proc/mounts", encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return [("System disk", "/")]
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        device, path, file_system = parts[0], parts[1], parts[2]
        path = path.replace("\\040", " ")
        local = device.startswith("/dev/") and not device.startswith("/dev/loop")
        if not local and file_system not in _NETWORK_FILE_SYSTEMS:
            continue
        if device in seen:
            continue
        seen.add(device)
        name = "System disk" if path == "/" else os.path.basename(path) or path
        found.append((name, path))
    return found or [("System disk", "/")]


def _windows_mounts() -> List[Tuple[str, str]]:
    lister = getattr(os, "listdrives", None)
    if lister is not None:
        roots = list(lister())
    else:
        roots = [
            f"{letter}:\\"
            for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            if os.path.exists(f"{letter}:\\")
        ]
    return [(root.rstrip("\\"), root) for root in roots]


def _mounts(platform: str) -> List[Tuple[str, str]]:
    if platform == "darwin":
        return _mac_mounts()
    if platform.startswith("linux"):
        return _linux_mounts()
    if platform.startswith("win"):
        return _windows_mounts()
    return [("System disk", "/")]


def _mac_details(path: str) -> Dict[str, Any]:
    """What macOS knows about the drive behind ``path``; empty when it won't say."""
    try:
        output = subprocess.run(
            ["/usr/sbin/diskutil", "info", "-plist", path],
            capture_output=True,
            timeout=_SECONDS_PER_DRIVE,
        ).stdout
        info = plistlib.loads(output)
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}
    details: Dict[str, Any] = {}
    if isinstance(info.get("Internal"), bool):
        details["external"] = not info["Internal"]
    if info.get("BusProtocol"):
        details["connection"] = str(info["BusProtocol"])
    file_system = info.get("FilesystemUserVisibleName") or info.get("FilesystemName")
    if file_system:
        details["format"] = str(file_system)
    return details


def _read(name: str, path: str, platform: str) -> Dict[str, Any]:
    usage = shutil.disk_usage(path)
    row: Dict[str, Any] = {
        "name": name,
        "path": path,
        "size": format_size(usage.total),
        "used": format_size(usage.total - usage.free),
        "free": format_size(usage.free),
        "percent_used": (
            round(100 * (usage.total - usage.free) / usage.total, 1)
            if usage.total
            else None
        ),
    }
    if platform == "darwin":
        row.update(_mac_details(path))
    try:
        block = os.statvfs(path).f_frsize
    except (AttributeError, OSError):
        block = 0
    # Seen on a large external drive on macOS: free space read as exactly
    # one block, and as a real figure a little later.
    if usage.total > 10**9 and 0 < usage.free <= block:
        row["note"] = (
            "Free space reads as a single block. Just after a drive is "
            "plugged in that can be a placeholder while it is still being "
            "counted, so read it again in a minute before calling it full."
        )
    return row


def drives(platform: Optional[str] = None) -> List[Dict[str, Any]]:
    """Each drive on this computer with its size, used and free space."""
    platform = platform or sys.platform
    results: List[Optional[Dict[str, Any]]] = []
    workers = []
    for index, (name, path) in enumerate(_mounts(platform)):
        results.append(None)

        def work(index=index, name=name, path=path) -> None:
            try:
                results[index] = _read(name, path, platform)
            except OSError as exc:
                results[index] = {
                    "name": name,
                    "path": path,
                    "error": f"could not be read: {exc.strerror or exc}",
                }

        # Daemon threads: a drive that never answers must not hold the turn
        # or keep the process from exiting.
        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        workers.append((worker, name, path))
    for index, (worker, name, path) in enumerate(workers):
        worker.join(_SECONDS_PER_DRIVE * 2)
        if results[index] is None:
            results[index] = {"name": name, "path": path, "error": "did not answer"}
    return [row for row in results if row is not None]


def list_drives() -> Dict[str, Any]:
    """List this computer's drives: the built-in disk and any external, USB
    or network drive attached, each with its size, used space and free space.

    Use it for any question about storage, disk space or a drive the user
    names. It reads sizes only, never the files on a drive.
    """
    return {"ok": True, "drives": drives()}


def as_text(rows: List[Dict[str, Any]]) -> str:
    """The drives as lines of text, for a host that passes text to the model."""
    lines = []
    for row in rows:
        if row.get("error"):
            lines.append(f"{row['name']} ({row['path']}): {row['error']}")
            continue
        kind = ", ".join(
            part
            for part in (
                (
                    "external"
                    if row.get("external")
                    else "built-in"
                    if "external" in row
                    else ""
                ),
                row.get("connection") or "",
                row.get("format") or "",
            )
            if part
        )
        line = (
            f"{row['name']} ({row['path']}): {row['size']} in total, "
            f"{row['used']} used, {row['free']} free"
        )
        if row.get("percent_used") is not None:
            line += f" ({row['percent_used']}% used)"
        if kind:
            line += f" [{kind}]"
        if row.get("note"):
            line += f" Note: {row['note']}"
        lines.append(line)
    return "\n".join(lines) or "No drives found."


__all__ = ["TOOL_NAME", "as_text", "drives", "format_size", "list_drives"]
