# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Backwards-compatible alias for :mod:`memorizz.prospection.store`."""

from ..prospection.store import PROSPECT_RECORD_TYPE
from ..prospection.store import STATE_RECORD_TYPE as RECORD_TYPE
from ..prospection.store import ProspectStore as ProactiveStore
from ..prospection.store import reconcile_store, utcnow

__all__ = [
    "PROSPECT_RECORD_TYPE",
    "ProactiveStore",
    "RECORD_TYPE",
    "reconcile_store",
    "utcnow",
]
