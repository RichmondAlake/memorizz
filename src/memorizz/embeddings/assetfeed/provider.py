# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

import logging
import os
from typing import Any, Dict, List, Optional

import requests

from .. import BaseEmbeddingProvider

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.assetfeed.com/api/v1/models"
# One request takes at most 64 inputs.
MAX_BATCH_SIZE = 64
_STATUS_LABELS = {
    401: "AssetFeed rejected the API key (401)",
    402: "Not enough AssetFeed credits (402)",
    429: "AssetFeed rate limit exceeded (429)",
}


class AssetFeedEmbeddingProvider(BaseEmbeddingProvider):
    """AssetFeed embedding provider (https://assetfeed.com/models/embeddings)."""

    DEFAULT_MODEL = "assetfeed/assetfeed-embed-v1"
    DEFAULT_DIMENSIONS = 1024
    SUPPORTED_DIMENSIONS = (1024, 512, 256)

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Parameters:
        -----------
        config : Dict[str, Any]
            Configuration dictionary with keys:
            - model: str (default: "assetfeed/assetfeed-embed-v1")
            - dimensions: int (1024, 512 or 256; default 1024, sent to the API
              only when set)
            - api_key: str (optional, uses env var ASSETFEED_API_KEY if not provided)
            - base_url: str (optional, default "https://api.assetfeed.com/api/v1/models")
            - timeout: float (seconds, default 60)
        """
        super().__init__(config)
        self.model = self.config.get("model") or self.DEFAULT_MODEL
        self.requested_dimensions = self.config.get("dimensions")
        if (
            self.requested_dimensions is not None
            and self.requested_dimensions not in self.SUPPORTED_DIMENSIONS
        ):
            raise ValueError(
                f"Dimensions {self.requested_dimensions} not supported for model "
                f"{self.model}. Supported dimensions: {list(self.SUPPORTED_DIMENSIONS)}"
            )
        self.dimensions = self.requested_dimensions or self.DEFAULT_DIMENSIONS
        self.api_key = self.config.get("api_key") or os.getenv("ASSETFEED_API_KEY")
        if not self.api_key:
            raise ValueError(
                "An AssetFeed API key is required: set config['api_key'] or the "
                "ASSETFEED_API_KEY environment variable."
            )
        self.base_url = str(self.config.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = float(self.config.get("timeout") or 60)

    def _post(self, texts: List[str], input_type: Optional[str]) -> List[List[float]]:
        """One embeddings request for at most ``MAX_BATCH_SIZE`` texts."""
        payload: Dict[str, Any] = {"model": self.model, "input": texts}
        if self.requested_dimensions is not None:
            payload["dimensions"] = self.requested_dimensions
        if input_type in ("query", "document"):
            payload["input_type"] = input_type
        response = requests.post(
            f"{self.base_url}/embeddings",
            json=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "memorizz-assetfeed-embeddings",
            },
            timeout=self.timeout,
        )
        if not response.ok:
            raise RuntimeError(
                _STATUS_LABELS.get(
                    response.status_code,
                    f"AssetFeed API error ({response.status_code})",
                )
            )
        rows = sorted(response.json()["data"], key=lambda row: row.get("index", 0))
        vectors = [list(row["embedding"]) for row in rows]
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"AssetFeed returned {len(vectors)} embeddings for {len(texts)} inputs"
            )
        return vectors

    def get_embedding(self, text: str, **kwargs) -> List[float]:
        """Embed one text. ``input_type`` may be "query" or "document"."""
        return self._post([str(text).replace("\n", " ")], kwargs.get("input_type"))[0]

    def get_embeddings(self, texts: List[str], **kwargs) -> List[List[float]]:
        """Embed texts in requests of at most 64, keeping the input order."""
        cleaned = [str(text).replace("\n", " ") for text in texts]
        input_type = kwargs.get("input_type")
        vectors: List[List[float]] = []
        for start in range(0, len(cleaned), MAX_BATCH_SIZE):
            vectors.extend(
                self._post(cleaned[start : start + MAX_BATCH_SIZE], input_type)
            )
        return vectors

    def get_dimensions(self) -> int:
        return self.dimensions

    def get_default_model(self) -> str:
        return self.model
