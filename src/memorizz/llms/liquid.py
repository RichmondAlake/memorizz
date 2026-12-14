# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Liquid AI's foundation models (LFM3) on the Liquid API.

The Liquid API speaks the OpenAI chat protocol at
``https://api.liquid.ai/openai/v1``, so :class:`Liquid` is a
:class:`~memorizz.llms.ModelGateway` with Liquid's address, key and model
facts built in. The same open weights also run on this machine (Ollama's
``lfm3:1.7b``, or ``LiquidAI/LFM3-1.7B-GGUF`` behind llama.cpp) and on
OpenRouter (``liquid/lfm-3-1.7b``); :data:`LFM3_ELSEWHERE` names each.

Liquid's decision models (``d1``) are separate: they answer typed questions
with probabilities and are configured in :mod:`memorizz.decision_models`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from .gateway import ModelGateway
from .model_catalog import LFM3_ELSEWHERE, LIQUID_MODELS
from .thinking import split_thinking, without_thinking

#: LFM3 reasons before every answer, so an output limit has to hold both.
#: A limit below this is raised to it (the reasoning alone can run long).
MIN_OUTPUT_TOKENS = 2048


class Liquid(ModelGateway):
    """A Liquid foundation model on the `Liquid API <https://docs.liquid.ai>`_.

    The key is read from ``LIQUID_API_KEY``::

        Liquid("lfm3-1.7b")
        Liquid("lfm3-1.7b", temperature=0.1, top_k=50, repetition_penalty=1.1)

    Tools, streaming and ``response_format`` (a JSON schema) work as on
    :class:`~memorizz.llms.OpenAI`. ``top_k`` and ``repetition_penalty`` are
    Liquid's own sampling options. LFM3 reasons before it answers; the
    reasoning is kept out of the answer and reported as reasoning, and
    ``max_tokens`` below 2,048 is raised so the answer still fits after it.
    """

    provider_name = "liquid"
    DEFAULT_BASE_URL = "https://api.liquid.ai/openai/v1"
    DEFAULT_API_KEY_ENV = "LIQUID_API_KEY"
    DEFAULT_MODEL = "lfm3-1.7b"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        **options: Any,
    ):
        self.top_k = int(top_k) if top_k is not None else None
        self.repetition_penalty = (
            float(repetition_penalty) if repetition_penalty is not None else None
        )
        name = str(model or self.DEFAULT_MODEL).strip()
        for limit in ("max_tokens", "max_completion_tokens"):
            if options.get(limit) is not None:
                options[limit] = max(int(options[limit]), MIN_OUTPUT_TOKENS)
        super().__init__(name, api_key=api_key, **options)
        for limit in ("max_tokens", "max_completion_tokens"):
            # The same floor for a limit that came in additional_config.
            saved = self._request_options.get(limit)
            if isinstance(saved, int) and not isinstance(saved, bool):
                self._request_options[limit] = max(saved, MIN_OUTPUT_TOKENS)

    def _infer_context_window_tokens(self, model: str) -> int:
        known = LIQUID_MODELS.get(str(model or "").lower())
        return int(known["context"]) if known else 128_000

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        if self.top_k is not None:
            config["top_k"] = self.top_k
        if self.repetition_penalty is not None:
            config["repetition_penalty"] = self.repetition_penalty
        return config

    def _request_body(self) -> Dict[str, Any]:
        body = super()._request_body()
        if self.top_k is not None:
            body.setdefault("top_k", self.top_k)
        if self.repetition_penalty is not None:
            body.setdefault("repetition_penalty", self.repetition_penalty)
        return body

    def _create_chat_completion(self, kwargs: Dict[str, Any]) -> Any:
        if kwargs.get("stream"):
            # A streamed answer reports its tokens in a last chunk.
            kwargs = {**kwargs, "stream_options": {"include_usage": True}}
        return super()._create_chat_completion(kwargs)

    def generate(self, messages, tools=None, tool_choice="auto"):
        answer = super().generate(messages, tools, tool_choice)
        if isinstance(answer, str):
            return split_thinking(answer)[1]
        try:
            # Tool calls: the text beside them is kept in the history.
            message = answer.choices[0].message
            if isinstance(message.content, str):
                message.content = split_thinking(message.content)[1] or None
        except (AttributeError, IndexError, TypeError):
            pass
        return answer

    def generate_stream(self, messages, tools=None, tool_choice="auto"):
        yield from without_thinking(
            super().generate_stream(messages, tools, tool_choice)
        )


__all__ = [
    "LFM3_ELSEWHERE",
    "LIQUID_MODELS",
    "MIN_OUTPUT_TOKENS",
    "Liquid",
]
