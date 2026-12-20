"""Offline, auditable text-token pricing. Calculated charges are not invoices.

Rates are USD per million tokens. Unknown usage/models/tiers are never priced
as zero. Register separate cards for Azure, Bedrock, discounts or other regions;
direct OpenAI list prices must not be applied to those deployments implicitly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Mapping
from urllib.parse import urlsplit

from .privacy import validate_opaque

PRICING_FIELDS = (
    "cost_usd",
    "cost_status",
    "cost_reason",
    "pricing_version",
    "pricing_source",
    "pricing_as_of",
    "service_tier",
    "cache_write_tokens",
)
# Where a provider documents the charge it reports with each response.
REPORTED_SOURCES = {"openrouter": "openrouter.ai/docs/use-cases/usage-accounting"}
# Why a call has no price when no card matches its provider, model and tier.
NO_RATE_CARD = "No rate card for this provider, model and service tier"


def token_count(value):
    """Accept measured non-negative integer counts, never booleans or estimates."""
    return value if type(value) is int and value >= 0 else None


@dataclass(frozen=True)
class RateCard:
    provider: str
    model: str
    input_per_million: Decimal
    output_per_million: Decimal
    cached_input_per_million: Decimal
    source_url: str
    as_of: str
    version: str
    service_tier: str = "default"
    cache_write_per_million: Decimal | None = None
    # Refuse unsupported long-context schedules instead of silently undercharging.
    max_input_tokens: int | None = None
    long_context_threshold: int | None = None
    long_input_multiplier: Decimal = Decimal(1)
    long_output_multiplier: Decimal = Decimal(1)

    def __post_init__(self):
        for key in (
            "input_per_million",
            "output_per_million",
            "cached_input_per_million",
            "cache_write_per_million",
            "long_input_multiplier",
            "long_output_multiplier",
        ):
            value = getattr(self, key)
            if value is None and key == "cache_write_per_million":
                continue
            try:
                number = Decimal(str(value))
            except InvalidOperation as exc:
                raise ValueError(f"Invalid rate: {key}") from exc
            if not number.is_finite() or number < 0:
                raise ValueError(f"Invalid rate: {key}")
            object.__setattr__(self, key, number)
        if not all(
            (self.provider, self.model, self.source_url, self.as_of, self.version)
        ):
            raise ValueError("Rate cards require identity and pricing provenance")
        date.fromisoformat(self.as_of)
        source = urlsplit(self.source_url)
        if (
            source.scheme != "https"
            or not source.hostname
            or source.query
            or source.fragment
            or source.username
            or source.password
        ):
            raise ValueError(
                "Pricing sources must be public HTTPS URLs without credentials or query strings"
            )
        for value in (
            self.provider,
            self.model,
            self.version,
            self.service_tier,
            self.source_url.removeprefix("https://"),
        ):
            validate_opaque(value)
            if len(value) > 240:
                raise ValueError(
                    "Pricing identifiers must be bounded to 240 characters"
                )


@dataclass(frozen=True)
class PricingRegistry:
    """Immutable registry safe to share between concurrent agent runs.

    Pass a custom registry to ``aggregate_usage(..., pricing=registry)`` or set
    ``agent.usage_pricing = registry`` to snapshot charges when calls complete.
    """

    cards: Mapping

    def __init__(self, cards=()):
        object.__setattr__(
            self,
            "cards",
            MappingProxyType(
                {
                    (card.provider.lower(), card.model, card.service_tier): card
                    for card in cards
                }
            ),
        )

    def quote(self, usage: Mapping) -> dict:
        def unknown(reason):
            return {"cost_usd": None, "cost_status": "unknown", "cost_reason": reason}

        provider = str(usage.get("provider") or "").lower()
        model = str(usage.get("model") or "")
        tier = str(usage.get("service_tier") or "default")
        reported = usage.get("provider_cost_usd")
        if reported is not None:
            # A gateway that bills per call says what the call cost; that is
            # the charge, so no rate card is needed.
            try:
                charged = Decimal(str(reported))
            except InvalidOperation:
                charged = None
            if charged is not None and charged.is_finite() and charged >= 0:
                return {
                    "cost_usd": str(charged),
                    "cost_status": "provider_reported",
                    "cost_reason": "The charge the provider reported for this call",
                    "pricing_version": f"{provider or 'provider'}-reported",
                    "pricing_source": REPORTED_SOURCES.get(provider, provider),
                    "pricing_as_of": date.today().isoformat(),
                }
        # Only OpenAI's dated snapshots inherit a base model's list rate.
        card = self.cards.get((provider, model, tier))
        if card is None and provider in {"openai", "anthropic"}:
            # Dated snapshots inherit their base model's list rate.
            base = re.sub(r"-\d{4}-\d{2}-\d{2}$|-\d{8}$", "", model)
            card = self.cards.get((provider, base, tier))
        if card is None:
            return unknown(NO_RATE_CARD)
        inputs = token_count(usage.get("input_tokens"))
        outputs = token_count(usage.get("output_tokens"))
        cached = token_count(usage.get("cached_tokens"))
        if cached is None and card.cached_input_per_million == card.input_per_million:
            # Cached input costs what other input costs, so an unreported split
            # (Ollama reports none) can't change the charge.
            cached = 0
        if inputs is None or outputs is None or cached is None:
            return unknown("Input, output or cached-token usage was not reported")
        writes = token_count(usage.get("cache_write_tokens"))
        if writes is None:
            if card.cache_write_per_million is not None:
                return unknown("Cache-write usage was not reported")
            writes = 0
        if cached + writes > inputs:
            return unknown("Cached and cache-write tokens exceed input tokens")
        if card.max_input_tokens is not None and inputs > card.max_input_tokens:
            return unknown("Long-context pricing requires a matching custom rate card")
        long = (
            card.long_context_threshold is not None
            and inputs > card.long_context_threshold
        )
        input_multiplier = card.long_input_multiplier if long else Decimal(1)
        output_multiplier = card.long_output_multiplier if long else Decimal(1)
        write_rate = card.cache_write_per_million
        if write_rate is None:
            write_rate = card.input_per_million
        cost = (
            (
                (inputs - cached - writes) * card.input_per_million
                + cached * card.cached_input_per_million
                + writes * write_rate
            )
            * input_multiplier
            + outputs * card.output_per_million * output_multiplier
        ) / Decimal(1_000_000)
        return {
            "cost_usd": str(cost),
            "cost_status": "calculated",
            "cost_reason": "List-rate calculation; not reconciled to an invoice"
            + ("; standard tier assumed" if not usage.get("service_tier") else ""),
            "pricing_version": card.version,
            # A scheme-free public source reference fits the content-free trace
            # contract, which deliberately prohibits arbitrary application URLs.
            "pricing_source": card.source_url.removeprefix("https://"),
            "pricing_as_of": card.as_of,
        }


def _openai_cards():
    rates = {
        "gpt-5.5": (5, 0.5, 30),
        "gpt-5.4": (2.5, 0.25, 15),
        "gpt-5.4-mini": (0.75, 0.075, 4.5),
        "gpt-5.4-nano": (0.2, 0.02, 1.25),
        "gpt-5.2": (1.75, 0.175, 14),
        "gpt-5.1": (1.25, 0.125, 10),
        "gpt-5": (1.25, 0.125, 10),
        "gpt-5-mini": (0.25, 0.025, 2),
        "gpt-5-nano": (0.05, 0.005, 0.4),
        "gpt-4.1": (2, 0.5, 8),
        "gpt-4.1-mini": (0.4, 0.1, 1.6),
        "gpt-4.1-nano": (0.1, 0.025, 0.4),
        "gpt-4o": (2.5, 1.25, 10),
        "gpt-4o-mini": (0.15, 0.075, 0.6),
        "o3": (2, 0.5, 8),
        "o4-mini": (1.1, 0.275, 4.4),
        "gpt-6.3-astra": (8, 0.4, 40),
        "gpt-6.2-astra": (8, 0.4, 40),
        "gpt-6.2-sol": (2, 0.1, 10),
        "gpt-6.1-terra": (1, 0.05, 5),
        "gpt-6-astra": (10, 1, 50),
        "gpt-6.1-sol": (2, 0.1, 10),
        "gpt-6-sol": (2, 0.2, 10),
        "gpt-6-luna": (0.1, 0.01, 0.5),
        "gpt-5.6-sol": (4, 0.4, 20),
        "gpt-5.6-terra": (2, 0.2, 12),
        "gpt-5.6-luna": (0.2, 0.02, 1.2),
    }
    updated_models = {"gpt-6.1-sol", "gpt-6-sol", "gpt-6-luna"}
    # Read from the price page on 2026-11-26; GPT-6.3 Astra on 2026-12-20.
    newest_models = {"gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra"}
    for model, (inputs, cached, outputs) in rates.items():
        new_cache = model.startswith(("gpt-5.6", "gpt-6-", "gpt-6."))
        long = model in {"gpt-5.5", "gpt-5.4"} or new_cache
        tiers = {"default": Decimal(1)}
        if model in updated_models | newest_models:
            # Fast mode also accepts the legacy priority tier name.
            tiers.update(
                fast=Decimal(2),
                priority=Decimal(2),
                batch=Decimal("0.5"),
            )
            if not model.startswith(("gpt-6.2", "gpt-6.3")):
                # Flex is being wound down and is not offered on GPT-6.2 or 6.3.
                tiers.update(flex=Decimal("0.5"))
        as_of = (
            "2026-12-20"
            if model == "gpt-6.3-astra"
            else "2026-11-26"
            if model in newest_models
            else "2026-10-03"
            if model in updated_models
            else "2026-09-07"
        )
        for tier, multiplier in tiers.items():
            yield RateCard(
                provider="openai",
                model=model,
                service_tier=tier,
                input_per_million=Decimal(str(inputs)) * multiplier,
                cached_input_per_million=Decimal(str(cached)) * multiplier,
                output_per_million=Decimal(str(outputs)) * multiplier,
                cache_write_per_million=Decimal(str(inputs))
                * Decimal("1.25")
                * multiplier
                if new_cache
                else None,
                source_url="https://developers.openai.com/api/docs/pricing",
                as_of=as_of,
                version=f"openai-{tier if tier != 'default' else 'standard'}-{as_of}",
                long_context_threshold=272_000 if long else None,
                long_input_multiplier=Decimal(2) if long else Decimal(1),
                long_output_multiplier=Decimal("1.5") if long else Decimal(1),
            )
    embedding_rates = {
        "text-embedding-3-small": Decimal("0.02"),
        "text-embedding-3-large": Decimal("0.13"),
        "text-embedding-ada-002": Decimal("0.10"),
    }
    for model, rate in embedding_rates.items():
        yield RateCard(
            provider="openai",
            model=model,
            service_tier="default",
            input_per_million=rate,
            cached_input_per_million=rate,
            output_per_million=Decimal(0),
            source_url="https://developers.openai.com/api/docs/pricing",
            as_of="2026-11-26",
            version="openai-standard-2026-11-26",
        )


def _anthropic_cards():
    # (input, cache read, output) USD per million tokens. 5-minute cache writes
    # bill at 1.25x input; MemoRizz does not request 1-hour writes.
    rates = {
        "claude-fable-5-2": (8, 0.2, 40),
        "claude-mythos-5-2": (8, 0.2, 40),
        "claude-fable-5-1": (10, 0.25, 50),
        "claude-mythos-5-1": (10, 0.25, 50),
        "claude-fable-5": (10, 1, 50),
        "claude-mythos-5": (10, 1, 50),
        "claude-opus-5-5": (4, 0.2, 20),
        "claude-opus-5": (5, 0.5, 25),
        "claude-opus-4-8": (5, 0.5, 25),
        "claude-opus-4-7": (5, 0.5, 25),
        "claude-opus-4-6": (5, 0.5, 25),
        "claude-opus-4-5": (5, 0.5, 25),
        "claude-sonnet-5-5": (2, 0.1, 10),
        "claude-sonnet-5": (2, 0.2, 10),
        "claude-sonnet-4-6": (3, 0.3, 15),
        "claude-sonnet-4-5": (3, 0.3, 15),
        "claude-haiku-5-5": (0.1, 0.01, 0.5),
        "claude-haiku-4-5": (1, 0.1, 5),
    }
    # These have a separate over-200K schedule; leave it unpriced, not guessed.
    short_context = {"claude-opus-4-5", "claude-sonnet-4-5", "claude-haiku-4-5"}
    # Haiku 5.5 bills a request whose prompt (cache reads and writes included)
    # is over 100,000 tokens at five times every rate.
    long_prompt = {"claude-haiku-5-5": 100_000}
    for model, (inputs, cached, outputs) in rates.items():
        as_of = (
            "2026-11-26"
            if model in {"claude-fable-5-2", "claude-mythos-5-2"}
            else "2026-10-21"
            if model in long_prompt or model == "claude-sonnet-5-5"
            else "2026-09-28"
        )
        multiplier = Decimal(5) if model in long_prompt else Decimal(1)
        yield RateCard(
            provider="anthropic",
            model=model,
            input_per_million=inputs,
            cached_input_per_million=cached,
            output_per_million=outputs,
            cache_write_per_million=Decimal(str(inputs)) * Decimal("1.25"),
            source_url="https://platform.claude.com/docs/en/about-claude/pricing",
            as_of=as_of,
            version=f"anthropic-standard-{as_of}",
            max_input_tokens=200_000 if model in short_context else None,
            long_context_threshold=long_prompt.get(model),
            long_input_multiplier=multiplier,
            long_output_multiplier=multiplier,
        )


def _gemini_cards(today=None):
    """Google's standard paid rates for the Gemini API, read 2026-11-26.

    (input, cached input, output) USD per million tokens; output includes
    thinking tokens. Google has announced new rates for some models from a
    set date, so those rows carry both and the date picks one. Explicit
    caches are also billed for storage by the hour; MemoRizz creates none.
    Gemini 3.5 Flash and 3.7 Flash are not on Google's price page and stay
    unpriced.
    """
    from datetime import date

    today = today or date.today()
    source = "https://aistudio.google.com/docs/pricing"
    rates = {
        "gemini-4-neon": (3, 0.15, 15),
        "gemini-4-hydrogen": (1.5, 0.075, 7.5),
        "gemini-3.5-flash-lite": (0.3, 0.03, 2.5),
        "gemini-3.1-flash-lite": (0.25, 0.025, 1.5),
        "gemini-3.1-pro-preview": (2, 0.2, 12),
        "gemini-3-flash-preview": (0.5, 0.05, 3),
    }
    # model: (until that day, from it, the day the rates change)
    dated = {
        "gemini-4-carbon": ((2, 0.1, 10), (4, 0.2, 20), date(2026, 12, 1)),
        "gemini-4-argon": ((2, 0.1, 10), (4, 0.2, 20), date(2026, 12, 1)),
        "gemini-3.8-flash": ((0.75, 0.075, 3.75), (1.5, 0.15, 7.5), date(2027, 1, 1)),
        "gemini-3.6-flash": ((0.75, 0.075, 3.75), (1.5, 0.15, 7.5), date(2027, 1, 1)),
    }
    as_of = {model: "2026-11-26" for model in rates}
    for model, (before, after, change) in dated.items():
        rates[model] = after if today >= change else before
        as_of[model] = change.isoformat() if today >= change else "2026-11-26"
    for model, (inputs, cached, outputs) in rates.items():
        # A prompt over 200,000 tokens doubles 3.1 Pro's input and cached
        # rates and raises its output rate by half.
        long = model == "gemini-3.1-pro-preview"
        yield RateCard(
            provider="gemini",
            model=model,
            input_per_million=inputs,
            cached_input_per_million=cached,
            output_per_million=outputs,
            source_url=source,
            as_of=as_of[model],
            version=f"gemini-standard-{as_of[model]}",
            long_context_threshold=200_000 if long else None,
            long_input_multiplier=Decimal(2) if long else Decimal(1),
            long_output_multiplier=Decimal("1.5") if long else Decimal(1),
        )


def _liquid_cards():
    """Liquid's list rates for text tokens on the Liquid API, read 2026-12-13.

    (input, cached input, output) USD per million tokens. Image and audio
    tokens on the VL, audio and omni models are billed at other rates, which
    a text-token card does not cover.
    """
    from ..llms.model_catalog import LIQUID_MODELS

    for model, facts in LIQUID_MODELS.items():
        inputs, cached, outputs = facts["price"]
        yield RateCard(
            provider="liquid",
            model=model,
            input_per_million=inputs,
            cached_input_per_million=cached,
            output_per_million=outputs,
            source_url="https://www.liquid.ai/pricing",
            as_of="2026-12-13",
            version="liquid-standard-2026-12-13",
        )


DEFAULT_PRICING = PricingRegistry(
    (*_openai_cards(), *_anthropic_cards(), *_gemini_cards(), *_liquid_cards())
)
