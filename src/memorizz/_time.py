"""Small datetime helpers shared across MemoRizz modules.

Times are written as UTC with an explicit offset (``utc_now``,
``utc_now_iso``). Values without an offset were written by older code, so a
reader says how that writer meant them: ``naive="utc"`` for
``datetime.utcnow()`` and Oracle ``SYS_EXTRACT_UTC(...)`` values, or
``naive="local"`` for ``datetime.now()`` and Oracle ``CURRENT_TIMESTAMP`` in a
session on the machine's time zone.
"""

from datetime import datetime, timezone
from typing import Any, Optional


def utc_now() -> datetime:
    """The current time as an aware UTC datetime."""
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    """The current time as ISO-8601 with a ``+00:00`` offset."""
    return utc_now().isoformat()


def to_utc(value: Any, *, naive: str = "utc") -> Optional[datetime]:
    """A datetime, ISO-8601 string or epoch seconds as an aware UTC datetime.

    ``naive`` ("utc" or "local") says how a value without an offset was
    written. None when missing or unparseable.
    """
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        try:
            return datetime.fromtimestamp(float(text), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            pass
        if text[-1:] in ("Z", "z"):  # fromisoformat reads "Z" only from 3.11
            text = text[:-1] + "+00:00"
        try:
            value = datetime.fromisoformat(text)
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        if naive == "local":
            return value.astimezone(timezone.utc)
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def to_epoch(value: Any, *, naive: str = "utc") -> Optional[float]:
    """Epoch seconds for anything ``to_utc`` reads; None when it can't."""
    moment = to_utc(value, naive=naive)
    return moment.timestamp() if moment is not None else None


def parse_iso_datetime(value: Any) -> Optional[datetime]:
    """An ISO-8601 timestamp as written (naive stays naive); None when blank
    or unparseable."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def as_utc(value: Any) -> Optional[datetime]:
    """A datetime or ISO string as an aware datetime; naive values are taken
    as UTC. None when missing or unparseable."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def local_now(zone: Any = None) -> datetime:
    """Now as an aware datetime in ``zone`` (an IANA name such as
    ``"Europe/London"``), else in ``MEMORIZZ_DEFAULT_TIMEZONE``, else in
    this machine's time zone. A name that is not a known zone is skipped."""
    import os

    for name in (zone, os.environ.get("MEMORIZZ_DEFAULT_TIMEZONE")):
        name = str(name or "").strip()
        if not name:
            continue
        try:
            from zoneinfo import ZoneInfo

            return datetime.now(ZoneInfo(name))
        except Exception:
            continue
    return datetime.now().astimezone()


def spoken_date(moment: datetime) -> str:
    """A date the way a person writes it: ``Friday 5 December 2026``."""
    return f"{moment:%A} {moment.day} {moment:%B %Y}"


def now_for_prompt(zone: Any = None, *, now: Optional[datetime] = None) -> str:
    """Today's date and the time for a model's prompt, with the time zone:
    ``Friday 5 December 2026, 14:32 (Europe/London, UTC+00:00)``.

    ``zone`` is an IANA name; without one (or with an unknown one) it is
    this machine's time zone. ``now`` is for tests.
    """
    moment = now or local_now(zone)
    if moment.tzinfo is None:
        moment = moment.astimezone()
    offset = moment.strftime("%z")
    offset = f"UTC{offset[:3]}:{offset[3:]}" if len(offset) == 5 else "UTC"
    key = getattr(moment.tzinfo, "key", None) or moment.tzname() or ""
    label = offset if not key or key in {"UTC", offset} else f"{key}, {offset}"
    return f"{spoken_date(moment)}, {moment:%H:%M} ({label})"


__all__ = [
    "as_utc",
    "local_now",
    "now_for_prompt",
    "parse_iso_datetime",
    "spoken_date",
    "to_epoch",
    "to_utc",
    "utc_now",
    "utc_now_iso",
]
