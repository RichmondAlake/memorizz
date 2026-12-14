# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Reasoning written inline as ``<think>…</think>``, kept out of the answer.

Some models (Liquid's LFM3, Qwen3, DeepSeek R1) write their reasoning before
the answer in the same text. A server with a reasoning parser returns it in
its own field; one without leaves the tags in the answer. These helpers
separate the two, for a whole reply and for a stream.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, List, Tuple

OPEN, CLOSE = "<think>", "</think>"


def split_thinking(text: Any, opened: bool = False) -> Tuple[str, str]:
    """``(reasoning, answer)`` for a whole reply.

    ``opened`` says the prompt already opened the block (LFM3's chat template
    ends with ``<think>``), so the reply starts inside it. A reply with a
    closing tag and no opening one is read the same way.
    """
    if not isinstance(text, str) or not text:
        return "", text if isinstance(text, str) else ""
    body = text.lstrip()
    if body.startswith(OPEN):
        body, opened = body[len(OPEN) :], True
    elif not opened and CLOSE not in text:
        return "", text
    reasoning, closed, answer = body.partition(CLOSE)
    if not closed:
        # The block never closed: the reply ran out while still reasoning.
        return (reasoning.strip(), "") if opened else ("", text)
    return reasoning.strip(), answer.lstrip()


class ThinkingSplitter:
    """Separates a streamed reply into reasoning and answer pieces.

    ``feed`` returns ``("reasoning" | "content", text)`` pieces as soon as
    they are certain; a tag cut across two chunks is held until it is whole.
    """

    def __init__(self, opened: bool = False):
        self._state = "thinking" if opened else "start"
        self._held = ""
        self._trim = False

    def feed(self, text: str) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        self._held += text or ""
        while self._held:
            if self._state == "start":
                body = self._held.lstrip()
                if not body or (len(body) < len(OPEN) and OPEN.startswith(body)):
                    return out  # nothing yet, or part of the opening tag
                if body.startswith(OPEN):
                    self._held, self._state = body[len(OPEN) :], "thinking"
                else:
                    self._state = "answer"
                continue
            if self._state == "thinking":
                end = self._held.find(CLOSE)
                if end >= 0:
                    if self._held[:end]:
                        out.append(("reasoning", self._held[:end]))
                    self._held = self._held[end + len(CLOSE) :]
                    self._state, self._trim = "answer", True
                    continue
                # Keep back a tail that could be the start of the closing tag.
                keep = next(
                    (
                        size
                        for size in range(min(len(CLOSE) - 1, len(self._held)), 0, -1)
                        if CLOSE.startswith(self._held[-size:])
                    ),
                    0,
                )
                ready = self._held[: len(self._held) - keep]
                if ready:
                    out.append(("reasoning", ready))
                self._held = self._held[len(self._held) - keep :]
                return out
            piece, self._held = self._held, ""
            if self._trim:
                piece = piece.lstrip()
                if not piece:
                    return out
                self._trim = False
            out.append(("content", piece))
        return out

    def flush(self) -> List[Tuple[str, str]]:
        """What was still held when the stream ended."""
        held, self._held = self._held, ""
        if not held:
            return []
        return [("reasoning" if self._state == "thinking" else "content", held)]


def without_thinking(
    events: Iterable[Dict[str, Any]], opened: bool = False
) -> Iterator[Dict[str, Any]]:
    """A provider's stream events with inline reasoning moved to
    ``reasoning`` events: the answer's deltas, the final text and the text
    beside tool calls no longer carry it."""
    splitter = ThinkingSplitter(opened)
    answer = ""

    def pieces(found: List[Tuple[str, str]]) -> Iterator[Dict[str, Any]]:
        nonlocal answer
        for kind, piece in found:
            if kind == "content":
                answer += piece
            yield {"type": kind, "content": piece}

    for event in events:
        kind = event.get("type")
        if kind == "content":
            yield from pieces(splitter.feed(event.get("content") or ""))
        elif kind == "done":
            yield from pieces(splitter.flush())
            yield {**event, "content": answer}
        elif kind == "tool_calls":
            yield from pieces(splitter.flush())
            try:
                event["response"].choices[0].message.content = answer or None
            except (AttributeError, IndexError, KeyError, TypeError):
                pass
            yield event
        else:
            yield event


__all__ = ["ThinkingSplitter", "split_thinking", "without_thinking"]
