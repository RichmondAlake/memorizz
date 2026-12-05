# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Configuration policy for MemoRizz's prospection loop.

Defaults to ``enabled=False`` (``prospection=False``). When enabled, the loop
runs change-driven (``tick_mode="event"``) by default, bounded by a daily token
budget, and feeds top-ranked prospects to the main thread at natural turn
boundaries.

Autonomy is gated deterministically by reversibility:

* ``level="low"`` (``auto_run_max_risk_tier=-1``): propose only; main thread /
  user decides everything.
* ``level="medium"`` (``auto_run_max_risk_tier=0``): background process may run
  Tier 0 read-only preparation; Tier 1/2 wait for confirmation.
* ``level="high"`` (``auto_run_max_risk_tier=1``): background process may run
  Tier 0 and Tier 1 reversible internal actions; Tier 2 (outbound / destructive
  / approval-required / untrusted external) ALWAYS requires user confirmation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Dict, Tuple

from .models import DEFAULT_SEED_WEIGHTS, SEED_KINDS

#: Autonomy levels: suggest only; Tier 0 read-only prep; Tier 0-1 reversible.
LEVELS = ("low", "medium", "high")

#: Supported tick modes.
TICK_MODES = ("event", "clock", "async")

#: Supported event-driven triggers.
EVENT_TRIGGERS = (
    "turn_end",
    "memory_write_important",
    "compaction",
    "session_end",
)

#: ``scan_tools`` value meaning every declared read-only external tool.
ALL_READ_ONLY = "*"

_LEVEL_DEFAULT_MAX_RISK: Dict[str, int] = {
    "low": -1,
    "medium": 0,
    "high": 1,
}


@dataclass(frozen=True)
class ProspectionPolicy:
    """Settings governing an agent's prospection loop."""

    enabled: bool = False
    level: str = "low"
    #: Tick mode: ``"event"`` (default), ``"clock"``, or ``"async"``.
    tick_mode: str = "event"
    #: Interval in minutes when ``tick_mode="clock"`` (or worker ticks).
    clock_interval_minutes: int = 15
    #: Lifecycle hooks that trigger an event-driven prospection pass.
    event_triggers: Tuple[str, ...] = EVENT_TRIGGERS
    #: Maximum tokens spent on prospection passes per UTC day (before adaptation).
    token_budget_per_day: int = 50_000
    #: Adapt token budget up on useful outcomes and down on rejected/unused ones.
    adaptive_budget: bool = True
    #: Evaluations allowed per UTC day (safety cap alongside token budget).
    daily_evaluations: int = 24
    #: Autonomous actions allowed per UTC day.
    daily_actions: int = 10
    #: Minimum seconds between two passes unless forced.
    cooldown_seconds: int = 120
    #: Seconds between scheduled ticks (mirrors ``clock_interval_minutes * 60``).
    scan_interval_seconds: int = 900
    #: Maximum candidate seeds selected per pass.
    max_seeds_per_pass: int = 5
    #: Maximum prospects pulled into main-thread context at a turn boundary.
    top_k_to_main_thread: int = 3
    #: Minimum score required for a prospect to be written/surfaced.
    min_score: float = 0.4
    #: Highest deterministic risk tier allowed to execute automatically:
    #: -1 = never, 0 = Tier 0 read-only prep, 1 = Tier 1 reversible internal.
    #: Tier 2 (outbound/destructive/approval-required) is NEVER permitted.
    auto_run_max_risk_tier: int = -1
    #: Default expiry lifetime for newly created prospects, in hours.
    default_expiry_hours: int = 72
    #: Opt-in shadow mode: simulate and log prospects without surfacing or acting.
    shadow: bool = False
    #: Pull top-k live prospects into main-thread context at turn boundaries.
    surface_to_main_thread: bool = True
    #: Experimental habit prediction from recurring request patterns.
    predict: bool = False
    #: Accepted instances of a predicted routine before autonomous execution.
    auto_after: int = 3
    #: Declared read-only tools the recombiner may query as external sources.
    scan_tools: Tuple[str, ...] = ()
    #: Allow prospects derived from external source content to run without
    #: explicit per-prospect user acceptance (approval-gated tools still pause).
    allow_external_actions: bool = False
    #: Minimum context characters when no non-empty stored seeds exist.
    min_context_chars: int = 40
    #: Maximum model/tool rounds for one recombiner pass.
    max_steps: int = 10
    #: Legacy pending window (minutes) for backwards compatibility.
    pending_minutes: int = 15
    #: Default snooze duration when the user clicks "Not now".
    snooze_seconds: int = 3600
    #: Optional per-agent overrides for seed-kind drive priorities.
    seed_weights: Tuple[Tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        level = str(self.level or "low").strip().lower()
        if level not in LEVELS:
            raise ValueError(
                f"prospection level must be one of {', '.join(LEVELS)} "
                f"(or 'ultra'), not {self.level!r}"
            )
        object.__setattr__(self, "level", level)

        tick_mode = str(self.tick_mode or "event").strip().lower()
        if tick_mode not in TICK_MODES:
            raise ValueError(
                f"prospection tick_mode must be one of {', '.join(TICK_MODES)}, "
                f"not {self.tick_mode!r}"
            )
        object.__setattr__(self, "tick_mode", tick_mode)

        triggers = self.event_triggers
        if isinstance(triggers, str):
            triggers = (triggers,)
        normalized_triggers = tuple(
            str(t).strip().lower() for t in (triggers or ()) if str(t).strip()
        )
        invalid_triggers = [t for t in normalized_triggers if t not in EVENT_TRIGGERS]
        if invalid_triggers:
            raise ValueError(
                "Unknown prospection event_triggers: " + ", ".join(invalid_triggers)
            )
        object.__setattr__(self, "event_triggers", normalized_triggers)

        tools = self.scan_tools
        if isinstance(tools, str):
            tools = (tools,)
        object.__setattr__(
            self,
            "scan_tools",
            tuple(str(t).strip() for t in tools or () if str(t).strip()),
        )

        if isinstance(self.seed_weights, dict):
            pairs = tuple(
                sorted(
                    (str(k).strip().lower(), float(v))
                    for k, v in self.seed_weights.items()
                )
            )
            object.__setattr__(self, "seed_weights", pairs)
        else:
            pairs = tuple(
                (str(k).strip().lower(), float(v)) for k, v in (self.seed_weights or ())
            )
            object.__setattr__(self, "seed_weights", pairs)
        for kind, weight in self.seed_weights:
            if kind not in SEED_KINDS:
                raise ValueError(f"Unknown prospection seed kind: {kind!r}")
            if weight < 0.0 or weight > 2.0:
                raise ValueError(
                    f"prospection seed weight for {kind!r} must be between 0.0 and 2.0"
                )

        if (
            isinstance(self.auto_run_max_risk_tier, bool)
            or not isinstance(self.auto_run_max_risk_tier, int)
            or self.auto_run_max_risk_tier not in (-1, 0, 1)
        ):
            raise ValueError(
                "prospection auto_run_max_risk_tier must be -1, 0, or 1 "
                "(Tier 2 outbound/destructive actions always require user confirmation)"
            )

        if (
            isinstance(self.min_score, bool)
            or not isinstance(self.min_score, (int, float))
            or not (0.0 <= float(self.min_score) <= 1.0)
        ):
            raise ValueError("prospection min_score must be between 0.0 and 1.0")
        object.__setattr__(self, "min_score", float(self.min_score))

        for name in (
            "token_budget_per_day",
            "daily_evaluations",
            "daily_actions",
            "cooldown_seconds",
            "scan_interval_seconds",
            "top_k_to_main_thread",
            "auto_after",
            "min_context_chars",
            "max_steps",
            "pending_minutes",
            "snooze_seconds",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
            ):
                raise ValueError(f"prospection {name} must be a number of 0 or more")
            object.__setattr__(self, name, int(value))

        for name in (
            "clock_interval_minutes",
            "max_seeds_per_pass",
            "default_expiry_hours",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 1
            ):
                raise ValueError(f"prospection {name} must be at least 1")
            object.__setattr__(self, name, int(value))

        if self.max_steps < 4:
            raise ValueError("prospection max_steps must be at least 4")

    @classmethod
    def off(cls) -> "ProspectionPolicy":
        return cls(enabled=False)

    @classmethod
    def from_value(cls, value: Any) -> "ProspectionPolicy":
        """Normalize ``False``/``None``/``True``/level/dict/policy."""
        if isinstance(value, cls):
            return value
        if value is None or value is False:
            return cls.off()
        if value is True:
            return cls(enabled=True, level="low", auto_run_max_risk_tier=-1)
        if isinstance(value, str):
            name = value.strip().lower()
            if name in ("", "off", "none", "false"):
                return cls.off()
            if name in ("on", "true"):
                return cls(enabled=True, level="low", auto_run_max_risk_tier=-1)
            if name == "ultra":
                return cls(
                    enabled=True,
                    level="high",
                    predict=True,
                    auto_run_max_risk_tier=1,
                )
            if name in LEVELS:
                return cls(
                    enabled=True,
                    level=name,
                    auto_run_max_risk_tier=_LEVEL_DEFAULT_MAX_RISK[name],
                )
            raise ValueError(
                f"prospection level must be one of {', '.join(LEVELS)} "
                f"(or 'ultra'), not {value!r}"
            )
        if isinstance(value, dict):
            known = {f.name for f in fields(cls)}
            unknown = sorted(set(value) - known - {"scan"})
            if unknown:
                raise ValueError(
                    "Unknown prospection setting(s): " + ", ".join(unknown)
                )
            settings = {k: v for k, v in value.items() if k in known}
            if "enabled" not in settings:
                raw_level = str(settings.get("level") or "").strip().lower()
                settings["enabled"] = raw_level not in ("off", "none", "false")
                if raw_level in ("off", "none", "false"):
                    settings["level"] = "low"
            if str(settings.get("level") or "").strip().lower() == "ultra":
                settings["level"] = "high"
                settings.setdefault("predict", True)
            resolved_level = str(settings.get("level") or "low").strip().lower()
            if (
                "auto_run_max_risk_tier" not in settings
                and resolved_level in _LEVEL_DEFAULT_MAX_RISK
            ):
                settings["auto_run_max_risk_tier"] = _LEVEL_DEFAULT_MAX_RISK[
                    resolved_level
                ]
            if (
                "clock_interval_minutes" in settings
                and "scan_interval_seconds" not in settings
            ):
                minutes = settings["clock_interval_minutes"]
                if (
                    isinstance(minutes, (int, float))
                    and not isinstance(minutes, bool)
                    and minutes >= 1
                ):
                    settings["scan_interval_seconds"] = int(minutes) * 60
            elif (
                "scan_interval_seconds" in settings
                and "clock_interval_minutes" not in settings
            ):
                secs = settings["scan_interval_seconds"]
                if (
                    isinstance(secs, (int, float))
                    and not isinstance(secs, bool)
                    and secs >= 60
                ):
                    settings["clock_interval_minutes"] = max(1, int(round(secs / 60)))
            if "scan" in value:
                scan = value.get("scan")
                if scan is True:
                    settings["scan_tools"] = (ALL_READ_ONLY,)
                elif scan is False or scan is None:
                    settings["scan_tools"] = ()
                elif isinstance(scan, str):
                    settings["scan_tools"] = (scan,)
                elif isinstance(scan, (list, tuple, set)):
                    settings["scan_tools"] = tuple(scan)
                else:
                    raise ValueError(
                        "prospection scan must be a bool, tool name, or list of tool names"
                    )
            if "scan_tools" in settings and settings["scan_tools"] is not None:
                tools = settings["scan_tools"]
                if isinstance(tools, str):
                    settings["scan_tools"] = (tools,)
                elif isinstance(tools, (list, tuple, set)):
                    settings["scan_tools"] = tuple(tools)
                else:
                    raise ValueError(
                        "prospection scan_tools must be a tool name or list of tool names"
                    )
            if "event_triggers" in settings and settings["event_triggers"] is not None:
                triggers = settings["event_triggers"]
                if isinstance(triggers, str):
                    settings["event_triggers"] = (triggers,)
                elif isinstance(triggers, (list, tuple, set)):
                    settings["event_triggers"] = tuple(triggers)
                else:
                    raise ValueError(
                        "prospection event_triggers must be a trigger name or list of trigger names"
                    )
            return cls(**settings)
        raise ValueError(
            "prospection must be a bool, a level ('low', 'medium', 'high', 'ultra'), "
            "a dict of settings or a ProspectionPolicy"
        )

    def with_settings(self, **settings: Any) -> "ProspectionPolicy":
        merged = self.to_dict()
        merged.update(settings)
        # Re-sync default auto_run_max_risk_tier if level changed without explicit tier
        if "level" in settings and "auto_run_max_risk_tier" not in settings:
            lvl = str(settings["level"] or "").strip().lower()
            if lvl == "ultra":
                merged["level"] = "high"
                merged.setdefault("predict", True)
                merged["auto_run_max_risk_tier"] = 1
            elif lvl in _LEVEL_DEFAULT_MAX_RISK:
                merged["auto_run_max_risk_tier"] = _LEVEL_DEFAULT_MAX_RISK[lvl]
        if (
            "clock_interval_minutes" in settings
            and "scan_interval_seconds" not in settings
        ):
            merged.pop("scan_interval_seconds", None)
        elif (
            "scan_interval_seconds" in settings
            and "clock_interval_minutes" not in settings
        ):
            merged.pop("clock_interval_minutes", None)
        return self.from_value(merged)

    def seed_weight_map(self) -> Dict[str, float]:
        weights = dict(DEFAULT_SEED_WEIGHTS)
        for kind, weight in self.seed_weights:
            weights[kind] = float(weight)
        return weights

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["scan_tools"] = list(self.scan_tools)
        value["event_triggers"] = list(self.event_triggers)
        value["seed_weights"] = {k: float(v) for k, v in self.seed_weights}
        return value

    @property
    def acts(self) -> bool:
        """Whether autonomous execution is permitted (non-shadow, tier >= 0)."""
        return self.enabled and not self.shadow and self.auto_run_max_risk_tier >= 0

    @property
    def label(self) -> str:
        if not self.enabled:
            return "off"
        if self.shadow:
            return "shadow"
        if self.level == "high" and self.predict:
            return "ultra"
        return self.level


# Backwards-compatible alias for callers expecting dataclass replace
def _replace_policy(policy: ProspectionPolicy, **kwargs: Any) -> ProspectionPolicy:
    return replace(policy, **kwargs)
