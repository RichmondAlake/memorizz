# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""LinkedIn, as a built-in connector.

LinkedIn has no MCP server of its own, so MemoRizz runs one in-process over
LinkedIn's public API. A self-serve LinkedIn app can read the member's own
profile (Sign In with LinkedIn using OpenID Connect) and post as the member
(Share on LinkedIn); everything else (the feed, messages, connections,
reading posts) needs LinkedIn's partner approval, so there are no tools for
it. Community servers that read those by driving a browser with your cookies
break LinkedIn's terms, and MemoRizz doesn't use them.

Self-serve sign-ins last 60 days and LinkedIn issues them no refresh token:
after that the connector asks to sign in again.
"""

from __future__ import annotations

import asyncio
import os
import re
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional
from urllib.parse import quote

import requests

from .oauth2 import OAuthEndpoints

if TYPE_CHECKING:  # pragma: no cover
    from . import BuiltinContext

API_ROOT = "https://api.linkedin.com"
# LinkedIn versions its REST API by month and retires each after about a year.
DEFAULT_API_VERSION = "202611"
API_VERSION_ENV = "MEMORIZZ_LINKEDIN_API_VERSION"
REQUEST_TIMEOUT_SECONDS = 30
MAX_POST_CHARACTERS = 3000

ENDPOINTS = OAuthEndpoints(
    authorize_url="https://www.linkedin.com/oauth/v2/authorization",
    token_url="https://www.linkedin.com/oauth/v2/accessToken",
    scopes=("openid", "profile", "email", "w_member_social"),
    client_auth="client_secret_post",
)

INSTRUCTIONS = (
    "Read the signed-in member's LinkedIn profile and publish or delete posts "
    "as them. LinkedIn gives apps no access to the feed, messages, "
    "connections or other people's posts, so don't promise those."
)

# Characters LinkedIn's post text format reserves; unescaped, they can cut a
# post short or turn into markup.
_RESERVED = set("\\|{}@[]()<>#*_~")
_URL = re.compile(r"https?://[^\s<>()\[\]{}]+")


def _escape(text: str) -> str:
    return "".join(f"\\{char}" if char in _RESERVED else char for char in text)


def escape_commentary(text: str) -> str:
    """Post text as LinkedIn shows it: reserved characters escaped, links kept
    as written so they still work."""
    parts, last = [], 0
    for match in _URL.finditer(text):
        parts.append(_escape(text[last : match.start()]))
        parts.append(match.group(0))
        last = match.end()
    parts.append(_escape(text[last:]))
    return "".join(parts)


def api_version() -> str:
    value = os.environ.get(API_VERSION_ENV, "").strip()
    return value if value.isdigit() and len(value) == 6 else DEFAULT_API_VERSION


class LinkedInError(RuntimeError):
    """A LinkedIn answer the model should read and act on."""


def _message(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return (response.text or "").strip()[:300]
    if isinstance(payload, dict):
        return str(
            payload.get("message")
            or payload.get("error_description")
            or payload.get("error")
            or ""
        )[:300]
    return ""


class LinkedInClient:
    """LinkedIn's REST API with the connector's sign-in."""

    def __init__(self, context: "BuiltinContext"):
        self.context = context

    def _request(
        self,
        method: str,
        url: str,
        *,
        json: Optional[Dict[str, Any]] = None,
        rest: bool = True,
    ) -> requests.Response:
        headers = {"Authorization": f"Bearer {self.context.access_token()}"}
        if rest:
            headers.update(
                {
                    "LinkedIn-Version": api_version(),
                    "X-Restli-Protocol-Version": "2.0.0",
                }
            )
        try:
            response = requests.request(
                method,
                url,
                json=json,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            raise LinkedInError(
                f"Could not reach LinkedIn ({type(exc).__name__}). Try again."
            ) from exc
        if response.status_code < 400:
            return response
        detail = _message(response)
        if response.status_code == 401:
            self.context.note_lapsed()
            raise LinkedInError(
                "LinkedIn refused the saved sign-in (it expired or was revoked). "
                "Sign in again on the Connectors page or with /connect linkedin."
            )
        if response.status_code == 403:
            raise LinkedInError(
                "LinkedIn refused this. The LinkedIn app needs the Share on "
                "LinkedIn product, and the sign-in must include the "
                f"w_member_social permission. LinkedIn said: {detail or 'forbidden'}"
            )
        if response.status_code == 426 or "version" in detail.lower():
            raise LinkedInError(
                f"LinkedIn no longer accepts API version {api_version()}. Set "
                f"{API_VERSION_ENV} to a current version (YYYYMM). LinkedIn said: "
                f"{detail}"
            )
        if response.status_code == 429:
            raise LinkedInError(
                "LinkedIn's daily limit was reached (about 150 requests per member "
                "a day). Try again tomorrow."
            )
        raise LinkedInError(
            f"LinkedIn answered HTTP {response.status_code}: {detail or 'no details'}"
        )

    def profile(self) -> Dict[str, Any]:
        info = self._request("GET", f"{API_ROOT}/v2/userinfo", rest=False).json()
        member = str(info.get("sub") or "")
        if member:
            self.context.remember({"linkedin_member": member})
        return {
            "name": info.get("name"),
            "given_name": info.get("given_name"),
            "family_name": info.get("family_name"),
            "email": info.get("email"),
            "picture": info.get("picture"),
            "locale": info.get("locale"),
            "member_urn": f"urn:li:person:{member}" if member else None,
        }

    def author(self) -> str:
        member = self.context.recall("linkedin_member")
        if not member:
            member = (self.profile().get("member_urn") or "").rsplit(":", 1)[-1]
        if not member:
            raise LinkedInError("LinkedIn did not say who is signed in.")
        return f"urn:li:person:{member}"

    def create_post(self, text: str, visibility: str) -> Dict[str, Any]:
        body = {
            "author": self.author(),
            "commentary": escape_commentary(text),
            "visibility": visibility,
            "distribution": {
                "feedDistribution": "MAIN_FEED",
                "targetEntities": [],
                "thirdPartyDistributionChannels": [],
            },
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }
        response = self._request("POST", f"{API_ROOT}/rest/posts", json=body)
        urn = response.headers.get("x-restli-id") or response.headers.get("X-RestLi-Id")
        return {
            "posted": True,
            "post_urn": urn,
            "url": f"https://www.linkedin.com/feed/update/{urn}/" if urn else None,
            "visibility": visibility,
        }

    def delete_post(self, post_urn: str) -> Dict[str, Any]:
        self._request("DELETE", f"{API_ROOT}/rest/posts/{quote(post_urn, safe='')}")
        return {"deleted": True, "post_urn": post_urn}


def build(context: "BuiltinContext"):
    """The LinkedIn MCP server, bound to one connector's sign-in."""
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations

    from ..errors import MCPAuthorizationRequired

    client = LinkedInClient(context)
    server = MCPServer("linkedin", title="LinkedIn", instructions=INSTRUCTIONS)

    async def answer(call, *args):
        try:
            return await asyncio.to_thread(call, *args)
        except (LinkedInError, MCPAuthorizationRequired) as exc:
            # Only a ToolError's text reaches the model: mcp 2.3 turns any
            # other exception into a bare "Error executing tool <name>".
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="get_profile",
        title="Get my LinkedIn profile",
        description=(
            "The signed-in member's LinkedIn name, email, photo and member URN."
        ),
        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
    )
    async def get_profile() -> Dict[str, Any]:
        return await answer(client.profile)

    @server.tool(
        name="create_post",
        title="Post on LinkedIn",
        description=(
            "Publish a text post on the signed-in member's LinkedIn feed. "
            "Write the text exactly as it should appear (up to 3,000 "
            "characters); links are kept as written. visibility is "
            "PUBLIC (anyone) or CONNECTIONS (their network only)."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=False, openWorldHint=True
        ),
    )
    async def create_post(
        text: str, visibility: Literal["PUBLIC", "CONNECTIONS"] = "PUBLIC"
    ) -> Dict[str, Any]:
        text = str(text or "").strip()
        if not text:
            raise ToolError("The post text is empty.")
        if len(text) > MAX_POST_CHARACTERS:
            raise ToolError(
                f"The post is {len(text)} characters; LinkedIn allows "
                f"{MAX_POST_CHARACTERS}. Shorten it."
            )
        return await answer(client.create_post, text, visibility)

    @server.tool(
        name="delete_post",
        title="Delete a LinkedIn post",
        description=(
            "Delete one of the signed-in member's LinkedIn posts by its URN "
            "(urn:li:share:… or urn:li:ugcPost:…), as create_post returned it."
        ),
        annotations=ToolAnnotations(destructiveHint=True, openWorldHint=True),
    )
    async def delete_post(post_urn: str) -> Dict[str, Any]:
        post_urn = str(post_urn or "").strip()
        if not post_urn.startswith(("urn:li:share:", "urn:li:ugcPost:")):
            raise ToolError(
                "post_urn must look like urn:li:share:123 or urn:li:ugcPost:123."
            )
        return await answer(client.delete_post, post_urn)

    return server


__all__ = [
    "DEFAULT_API_VERSION",
    "ENDPOINTS",
    "LinkedInClient",
    "LinkedInError",
    "build",
    "escape_commentary",
]
