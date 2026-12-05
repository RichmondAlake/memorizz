# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Backwards-compatible alias for :mod:`memorizz.prospection.models`."""

from ..prospection.models import PROSPECT_STATUSES as STATUSES
from ..prospection.models import Prospect as Suggestion

__all__ = ["STATUSES", "Suggestion"]
