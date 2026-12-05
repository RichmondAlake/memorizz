# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Tool and procedural-memory capability catalog for the prospection loop.

Inspects the agent's live ``tool_manager`` (descriptions, schemas/parameters,
deterministic risk tiers from ``@governed_tool`` / MCP annotations) alongside
saved ``WORKFLOW_MEMORY`` and active ``SKILLBOX`` entries so the recombiner
only proposes actions the agent can genuinely carry out.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..enums import MemoryType
from .guard import action_risk_tier, tool_risk_tier

logger = logging.getLogger(__name__)

_EXCLUDED_TOOLS = frozenset({"mcp_call_tool"})


def _clip(text: Any, limit: int) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _extract_param_summary(meta: Optional[Dict[str, Any]], fn: Any) -> Dict[str, Any]:
    """Return compact required/optional parameter names & types."""
    required: List[str] = []
    optional: List[str] = []
    schema = None
    if isinstance(meta, dict):
        schema = meta.get("input_schema") or meta.get("parameters")
        if isinstance(schema, dict) and "properties" in schema:
            props = schema.get("properties") or {}
            req_set = set(schema.get("required") or [])
            for name, spec in props.items():
                ptype = ""
                if isinstance(spec, dict) and spec.get("type"):
                    ptype = f":{spec['type']}"
                label = f"{name}{ptype}"
                if name in req_set:
                    required.append(label)
                else:
                    optional.append(label)
            return {"required": required[:12], "optional": optional[:12]}
        if isinstance(schema, dict) and schema:
            for name, spec in schema.items():
                if name in ("type", "properties", "required", "additionalProperties"):
                    continue
                is_req = isinstance(spec, dict) and bool(spec.get("required"))
                ptype = (
                    f":{spec.get('type')}"
                    if isinstance(spec, dict) and spec.get("type")
                    else ""
                )
                label = f"{name}{ptype}"
                (required if is_req else optional).append(label)
            if required or optional:
                return {"required": required[:12], "optional": optional[:12]}

    if callable(fn):
        try:
            sig = inspect.signature(fn)
            for name, param in sig.parameters.items():
                if name in ("self", "cls") or param.kind in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                ):
                    continue
                if param.default is inspect.Parameter.empty:
                    required.append(name)
                else:
                    optional.append(name)
        except (TypeError, ValueError):
            pass
    return {"required": required[:12], "optional": optional[:12]}


@dataclass
class CapabilityEntry:
    """One live tool, saved workflow, or active learned skill."""

    name: str
    kind: str  # "tool", "workflow", "skill"
    description: str
    risk_tier: int
    declared: bool = True
    external_source: bool = False
    parameters: Dict[str, Any] = field(default_factory=dict)
    id: Optional[str] = None
    tools_used: List[str] = field(default_factory=list)
    status: str = "active"

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "risk_tier": int(self.risk_tier),
            "declared": bool(self.declared),
        }
        if self.kind == "tool":
            out["parameters"] = dict(self.parameters)
            out["external_source"] = bool(self.external_source)
        else:
            out["id"] = self.id
            out["tools_used"] = list(self.tools_used)
            out["status"] = self.status
        return out


class CapabilityCatalog:
    """Live tool + procedural memory snapshot for one prospection pass."""

    def __init__(
        self,
        tools: List[CapabilityEntry],
        workflows: List[CapabilityEntry],
        skills: List[CapabilityEntry],
    ):
        self.tools = list(tools)
        self.workflows = list(workflows)
        self.skills = list(skills)
        self._tools_by_name = {entry.name: entry for entry in self.tools}
        self._workflows_by_id = {
            str(entry.id): entry for entry in self.workflows if entry.id
        }
        self._workflows_by_name = {
            entry.name.lower(): entry for entry in self.workflows
        }
        self._skills_by_id = {str(entry.id): entry for entry in self.skills if entry.id}
        self._skills_by_name = {entry.name.lower(): entry for entry in self.skills}

    @classmethod
    def from_agent(
        cls,
        agent: Any,
        *,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> "CapabilityCatalog":
        tools: List[CapabilityEntry] = []
        manager = getattr(agent, "tool_manager", None)
        if manager is not None:
            for name in list(manager.list_tools() or []):
                if not name or name in _EXCLUDED_TOOLS or name.startswith("_memorizz"):
                    continue
                meta = None
                fn = None
                try:
                    meta = manager.get_tool_metadata(name)
                except Exception:
                    meta = None
                try:
                    fn = manager.get_tool_callable(name)
                except Exception:
                    fn = None
                desc = ""
                if isinstance(meta, dict):
                    desc = str(meta.get("description") or meta.get("docstring") or "")
                if not desc and fn is not None:
                    desc = inspect.getdoc(fn) or ""
                tier, declared, _why = tool_risk_tier(agent, name)
                is_external_source = _is_external_read_source(
                    agent, name, tier, declared, fn
                )
                tools.append(
                    CapabilityEntry(
                        name=name,
                        kind="tool",
                        description=_clip(desc or f"Tool {name}", 220),
                        risk_tier=tier,
                        declared=declared,
                        external_source=is_external_source,
                        parameters=_extract_param_summary(meta, fn),
                    )
                )

        workflows = cls._load_workflows(agent, memory_id=memory_id, user_id=user_id)
        skills = cls._load_skills(agent, user_id=user_id)
        return cls(tools=tools, workflows=workflows, skills=skills)

    @staticmethod
    def _load_workflows(
        agent: Any,
        *,
        memory_id: Optional[str],
        user_id: Optional[str],
    ) -> List[CapabilityEntry]:
        provider = getattr(agent, "memory_provider", None)
        if provider is None:
            return []
        try:
            kwargs: Dict[str, Any] = {}
            if user_id is not None or getattr(agent, "multi_tenant", False):
                kwargs["user_id"] = user_id
            rows = provider.list_all(MemoryType.WORKFLOW_MEMORY, **kwargs) or []
        except TypeError:
            try:
                rows = provider.list_all(MemoryType.WORKFLOW_MEMORY) or []
            except Exception:
                return []
        except Exception as exc:
            logger.debug("Workflow capability load skipped: %s", exc)
            return []

        agent_id = str(getattr(agent, "agent_id", "") or "")
        entries: List[CapabilityEntry] = []
        seen: set = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            if (
                agent_id
                and row.get("agent_id")
                and str(row.get("agent_id")) != agent_id
            ):
                continue
            if (
                memory_id
                and row.get("memory_id")
                and str(row.get("memory_id")) != str(memory_id)
            ):
                continue
            status = str(row.get("status") or "completed").lower()
            if status in ("failed", "cancelled"):
                continue
            wf_id = str(row.get("workflow_id") or row.get("_id") or row.get("id") or "")
            if not wf_id or wf_id in seen:
                continue
            seen.add(wf_id)
            name = str(row.get("name") or wf_id)
            tools_used = _extract_workflow_tools(row)
            tier, _ = action_risk_tier(agent, tools_used)
            desc = str(row.get("description") or row.get("user_query") or name)
            entries.append(
                CapabilityEntry(
                    name=name,
                    kind="workflow",
                    id=wf_id,
                    description=_clip(desc, 220),
                    risk_tier=tier,
                    tools_used=tools_used,
                    status=status,
                )
            )
            if len(entries) >= 15:
                break
        return entries

    @staticmethod
    def _load_skills(agent: Any, *, user_id: Optional[str]) -> List[CapabilityEntry]:
        provider = getattr(agent, "memory_provider", None)
        if provider is None:
            return []
        try:
            kwargs: Dict[str, Any] = {}
            if user_id is not None or getattr(agent, "multi_tenant", False):
                kwargs["user_id"] = user_id
            rows = provider.list_all(MemoryType.SKILLBOX, **kwargs) or []
        except TypeError:
            try:
                rows = provider.list_all(MemoryType.SKILLBOX) or []
            except Exception:
                return []
        except Exception as exc:
            logger.debug("Skillbox capability load skipped: %s", exc)
            return []

        agent_id = str(getattr(agent, "agent_id", "") or "")
        entries: List[CapabilityEntry] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            if (
                agent_id
                and row.get("agent_id")
                and str(row.get("agent_id")) != agent_id
            ):
                continue
            status = str(row.get("status") or "active").lower()
            if status not in ("active", "candidate", "shadow"):
                continue
            skill_id = str(row.get("skill_id") or row.get("_id") or row.get("id") or "")
            if not skill_id:
                continue
            name = str(row.get("name") or skill_id)
            tools_used = [
                str(t).strip() for t in (row.get("tools_used") or []) if str(t).strip()
            ]
            tier, _ = action_risk_tier(agent, tools_used)
            entries.append(
                CapabilityEntry(
                    name=name,
                    kind="skill",
                    id=skill_id,
                    description=_clip(
                        row.get("description") or row.get("content") or name, 220
                    ),
                    risk_tier=tier,
                    tools_used=tools_used,
                    status=status,
                )
            )
            if len(entries) >= 15:
                break
        return entries

    @property
    def tool_names(self) -> List[str]:
        return [entry.name for entry in self.tools]

    def validate_action(
        self,
        *,
        tools: Optional[Sequence[str]] = None,
        workflow_id: Optional[str] = None,
        tool_or_workflow: Optional[str] = None,
    ) -> Tuple[bool, List[str], Optional[str], Optional[str], str]:
        """Validate proposed tool names and workflow/skill references.

        Returns ``(ok, validated_tools, resolved_workflow_id, resolved_ref, error)``.
        Rejects hallucinated tools or workflows that the agent does not have.
        """
        raw_tools: List[str] = []
        if isinstance(tools, str):
            raw_tools = [t.strip() for t in tools.split(",") if t.strip()]
        elif isinstance(tools, (list, tuple, set)):
            raw_tools = [str(t).strip() for t in tools if str(t).strip()]

        resolved_wf_id = str(workflow_id or "").strip() or None
        resolved_ref = str(tool_or_workflow or "").strip() or None

        if resolved_ref:
            if resolved_ref.startswith("workflow:"):
                resolved_wf_id = resolved_ref.split(":", 1)[1].strip() or resolved_wf_id
            elif resolved_ref.startswith("skill:"):
                skill_key = resolved_ref.split(":", 1)[1].strip()
                skill = self._skills_by_id.get(skill_key) or self._skills_by_name.get(
                    skill_key.lower()
                )
                if skill is None:
                    return (
                        False,
                        [],
                        None,
                        None,
                        f"Unknown skill {skill_key!r}. Call read_capabilities to see available skills.",
                    )
                resolved_wf_id = skill.id
                resolved_ref = f"skill:{skill.id}"
                for t in skill.tools_used:
                    if t in self._tools_by_name and t not in raw_tools:
                        raw_tools.append(t)
            elif resolved_ref.startswith("tool:"):
                tool_name = resolved_ref.split(":", 1)[1].strip()
                if tool_name and tool_name not in raw_tools:
                    raw_tools.append(tool_name)
            elif resolved_ref in self._tools_by_name:
                if resolved_ref not in raw_tools:
                    raw_tools.append(resolved_ref)
                resolved_ref = f"tool:{resolved_ref}"
            elif (
                resolved_ref in self._workflows_by_id
                or resolved_ref.lower() in self._workflows_by_name
            ):
                resolved_wf_id = resolved_ref
            elif resolved_ref.lower() in ("none", "response", "reply"):
                resolved_ref = None
            else:
                return (
                    False,
                    [],
                    None,
                    None,
                    f"Unknown tool or workflow {resolved_ref!r}. Only cite tools/workflows returned by read_capabilities.",
                )

        if resolved_wf_id and not (resolved_ref or "").startswith("skill:"):
            wf = (
                self._workflows_by_id.get(resolved_wf_id)
                or self._workflows_by_name.get(resolved_wf_id.lower())
                or self._skills_by_id.get(resolved_wf_id)
                or self._skills_by_name.get(resolved_wf_id.lower())
            )
            if wf is None:
                return (
                    False,
                    [],
                    None,
                    None,
                    f"Unknown workflow/skill {resolved_wf_id!r}. Call read_capabilities to see available workflows.",
                )
            resolved_wf_id = wf.id
            resolved_ref = f"{wf.kind}:{wf.id}"
            for t in wf.tools_used:
                if t in self._tools_by_name and t not in raw_tools:
                    raw_tools.append(t)

        validated_tools: List[str] = []
        unknown_tools: List[str] = []
        for name in dict.fromkeys(raw_tools):
            if name in self._tools_by_name:
                validated_tools.append(name)
            else:
                unknown_tools.append(name)

        if unknown_tools:
            return (
                False,
                [],
                None,
                None,
                "Unknown tool(s): "
                + ", ".join(unknown_tools)
                + ". Only use tools returned by read_capabilities: "
                + (", ".join(self.tool_names[:25]) or "none"),
            )

        if not resolved_ref and validated_tools:
            resolved_ref = f"tool:{validated_tools[0]}"

        return True, validated_tools, resolved_wf_id, resolved_ref, ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tools": [entry.to_dict() for entry in self.tools],
            "workflows": [entry.to_dict() for entry in self.workflows],
            "skills": [entry.to_dict() for entry in self.skills],
        }

    def to_prompt_summary(self, limit: int = 30) -> str:
        lines: List[str] = []
        if self.tools:
            lines.append("Available tools:")
            for entry in self.tools[:limit]:
                req = ", ".join(entry.parameters.get("required") or [])
                opt = ", ".join(entry.parameters.get("optional") or [])
                sig = ", ".join(p for p in (req, f"[{opt}]" if opt else "") if p)
                tier_tag = f"T{entry.risk_tier}"
                lines.append(f"- {entry.name}({sig}) [{tier_tag}]: {entry.description}")
        else:
            lines.append("Available tools: none beyond answering in words.")
        if self.workflows:
            lines.append("Saved workflows:")
            for wf in self.workflows[:10]:
                tools_str = f" tools={wf.tools_used}" if wf.tools_used else ""
                lines.append(
                    f"- workflow:{wf.id} ({wf.name}) [T{wf.risk_tier}]{tools_str}: {wf.description}"
                )
        if self.skills:
            lines.append("Active skills:")
            for sk in self.skills[:10]:
                lines.append(
                    f"- skill:{sk.id} ({sk.name}) [T{sk.risk_tier}]: {sk.description}"
                )
        return "\n".join(lines)


def _is_external_read_source(
    agent: Any, name: str, tier: int, declared: bool, fn: Any
) -> bool:
    if tier != 0 or not declared or name in _EXCLUDED_TOOLS:
        return False
    try:
        if agent._mcp_call_target(name, {}) is not None:
            return True
    except Exception:
        pass
    module = str(getattr(fn, "__module__", "") or "")
    return not (module == "memorizz" or module.startswith("memorizz."))


def _extract_workflow_tools(row: Dict[str, Any]) -> List[str]:
    tools: List[str] = []
    steps = row.get("steps")
    if isinstance(steps, dict):
        for step in steps.values():
            if isinstance(step, dict):
                name = step.get("tool_name") or step.get("name") or step.get("tool")
                if isinstance(name, str) and name.strip() and name not in tools:
                    tools.append(name.strip())
    elif isinstance(steps, list):
        for step in steps:
            if isinstance(step, dict):
                name = step.get("tool_name") or step.get("name") or step.get("tool")
                if isinstance(name, str) and name.strip() and name not in tools:
                    tools.append(name.strip())
    for item in row.get("tools_used") or []:
        if isinstance(item, str) and item.strip() and item not in tools:
            tools.append(item.strip())
    return tools
