# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Backwards-compatible alias for :mod:`memorizz.prospection.policy`."""

from ..prospection.policy import ALL_READ_ONLY, LEVELS
from ..prospection.policy import ProspectionPolicy as ProactivePolicy

__all__ = ["ALL_READ_ONLY", "LEVELS", "ProactivePolicy"]
