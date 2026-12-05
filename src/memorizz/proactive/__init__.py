# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Backwards-compatible shim for :mod:`memorizz.prospection`.

Prefer ``memorizz.prospection`` (``ProspectionPolicy``, ``Prospect``,
``ProspectionEngine``, ``ProspectStore``) for all new code.
"""

from ..prospection import ALL_READ_ONLY, CAREFUL, LEVELS, OPEN
from ..prospection import Prospect as Suggestion
from ..prospection import ProspectionEngine as ProactiveEngine
from ..prospection import ProspectionPolicy as ProactivePolicy
from ..prospection import ProspectStore as ProactiveStore
from ..prospection import (
    acting,
    active_guard,
    guarded_policy,
    reconcile_store,
    run_worker,
)

__all__ = [
    "ALL_READ_ONLY",
    "CAREFUL",
    "LEVELS",
    "OPEN",
    "ProactiveEngine",
    "ProactivePolicy",
    "ProactiveStore",
    "Suggestion",
    "acting",
    "active_guard",
    "guarded_policy",
    "reconcile_store",
    "run_worker",
]
