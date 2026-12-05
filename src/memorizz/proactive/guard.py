# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Backwards-compatible alias for :mod:`memorizz.prospection.guard`."""

from ..prospection.guard import (
    CAREFUL,
    INTERNAL_DOMAINS,
    OPEN,
    acting,
    active_guard,
    guarded_policy,
)

__all__ = [
    "CAREFUL",
    "INTERNAL_DOMAINS",
    "OPEN",
    "acting",
    "active_guard",
    "guarded_policy",
]
