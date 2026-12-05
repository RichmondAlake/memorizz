# MCP Connectivity

Streaming is now the default delivery path. See the
[streaming contract, defaults and compatibility modes](streaming.md)
for the SDK event iterator, CLI opt-out, UI lifecycle and opt-in MCP answer events.
Full-answer completion validators still buffer until acceptance; Python `run()`
retains its complete-string return contract.

Memorizz has a first-class Model Context Protocol client built on the official
Python SDK. Agents can discover and call tools, list/read resources, expand
resource templates, and list/get prompts over:

- local `stdio` subprocesses;
- Streamable HTTP (the current remote transport); and
- legacy HTTP+SSE servers.

MCP calls are available to the agent through `mcp_*` facade tools, in the local
UI under **Connectors**, and through `memorizz connectors` and `memorizz mcp`.

Services are [connectors](connectors.md): you connect one once for your account
and switch it on for the agents that need it, and they share its sign-in.
Ready-made connectors cover Notion, Gmail, Google Calendar, Google Drive,
GitHub, Linear, Sentry, X and LinkedIn.

Install the optional protocol and credential dependencies first:

```bash
pip install "memorizz[mcp]"
# For the MCP management UI as well:
pip install "memorizz[mcp,ui]"
```

This page covers MemoRizz as an MCP client. To make MemoRizz memory and agents
available to other MCP clients, see [Expose MemoRizz as an MCP server](mcp-server.md).

## How agents see MCP tools

Each tool a server has listed becomes a tool of its own for the agent, named
`server__tool` (for example `f1__get_f1_next_event`) and carrying the server's
input schema. Calls still go through the connection's policy: blocked and
non-allowlisted tools are hidden, and tools that change data wait for approval.
Small local models handle these much better than the two-step
`mcp_list_tools` → `mcp_call_tool` facade, which remains as a fallback.

Tool lists are cached per agent in `~/.memorizz/mcp_tools/` after any
successful **Test**, **Tools** or `mcp_list_tools` call, and reused only while
the server's URL or command is unchanged. A connector's listing is also kept
for the account, so an agent switched on later has its tools at once.

A server that has never been listed gives the model only the facade on its
first turn. In a script, list the servers once after building the agent and
the first turn already has every tool under its own name:

```python
found = agent.discover_mcp_tools()            # or discover_mcp_tools("calendar")
print(found["tools"])                         # {"calendar": ["calendar__create_event", ...]}
print(found["errors"])                        # servers that could not be listed

agent.discover_mcp_tools(only_direct_tools=True)  # also remove the facade tools
```

A call the model makes through `mcp_call_tool` to a tool that has its own name
is recorded under that name (`calendar__create_event`) in the approval
proposal, the workflow step and the tool log, so a tool has one name however
the model reached it.

Each listed tool is also stored in the agent's toolbox memory, one record per
tool with an embedding of its name, description and argument names. With
progressive tool disclosure (the default), the tools shown to the model are
chosen by meaning first: "what's in my notes about the launch?" finds
`notion-search`. A tool the request names or describes clearly then fills any
slot left: two words of the request in the tool's name, or one plus its
description ("create a page" finds `notion-create-pages`). Chat filler such as
"can", "you" or "it" does not count. Without an embedding model, that word
rule alone decides. `discover_tools` finds the rest.

The toolbox index is updated in the background whenever a server's tools are
listed. Only tools whose name, description or arguments changed are embedded
again, tools the server no longer lists are removed, and changing the
embedding model embeds them all again. An empty listing (for example, a server
that has not been listed yet) never removes anything. Disconnecting a server
removes its tools. See [procedural memory](../memory-types/procedural.md#mcp-tools-in-toolbox-memory).

Every tool-calling run of an MCP-connected agent is kept as
[workflow memory](../memory-types/procedural.md#runs-kept-as-workflow-memory),
so you can review what it called, with which arguments, and how it ended.

When a model calls a tool it was not shown, the call does not run. If the name
is exact, the tool is disclosed and its schema returned so the next call fits;
a near-miss name (`notion-create-page`) gets the real name and schema instead.

Before a call runs, or asks for approval, its arguments are checked against the
tool's input schema:

- Two certain fixes are applied, using only the model's own values: a field the
  schema documents under a sibling object moves into it (a Notion page `title`
  goes into `properties`), and an object wrapping a single piece of text becomes
  that text where only a plain value is allowed.
- Anything else that does not fit fails with the location and the fix, for
  example `pages[0]: 'emoji' is not allowed here (allowed: content, icon, …)`,
  and never reaches the server.

A tool that changes data waits for approval whether it is called by name
(`notion__notion-create-pages`) or through `mcp_call_tool`. The playground's
approval card shows the exact arguments that will be sent.

## Find and attach servers

**Connectors → Add a connector** lists the ready-made connectors, and
**Browse MCP servers** searches the
[official MCP Registry](https://registry.modelcontextprotocol.io). Each result
offers the ways it can run: **Hosted** (a remote URL) or **Local** (an npm,
PyPI or Docker package started over stdio). Choosing one opens a short form
that shows the URL or exact command, asks only for the values the server needs
(tokens, environment variables, URL placeholders), and adds it as a connector.
Secrets go straight to the encrypted credential store. For hosted servers
MemoRizz detects whether the server uses OAuth sign-in, a token or no
authentication; OAuth servers get a **Sign in** button once added.

Registry entries are published by third parties. Check the repository before
connecting; a local package runs only when the agent or **Test** uses it, and
mutating tools still require approval. The public registry can take 30 seconds
or more for an uncached search; results are cached for ten minutes.

The playground has the same search under **Settings → MCP Servers**; what you
add there is switched on for the agent you're talking to. From the CLI:

```bash
memorizz mcp search linear      # presets and registry results, with the add command
memorizz mcp search linear --json
```

Set `MEMORIZZ_MCP_REGISTRY_URL` to use a private registry that implements the
same API.

## Personal productivity assistant

On **Agents → Create agent**, **Use template** on *Personal productivity
assistant* fills in the form with instructions, a persona and entity memory.
Saving the agent switches Gmail, Google Calendar and Notion on for it
(connecting them for your account if they aren't yet) and opens Connectors so
you can sign in to each one. The assistant drafts but never sends mail (Gmail's MCP
server has no send tool), reads your calendar, keeps Notion notes and tasks up
to date, and treats email and page content as information, never as
instructions. Drafts, labels and Notion edits wait for your approval.

Gmail and Google Calendar need one Google OAuth client (see below); enter its ID
and secret in the template's banner on the create form, or later with **Edit**.
In code:

```python
from memorizz.memagent.templates import PRODUCTIVITY_ASSISTANT, template_mcp_servers

agent = MemAgent(
    instruction=PRODUCTIVITY_ASSISTANT.instruction,
    memory_provider=provider,
    mcp_servers=template_mcp_servers(
        PRODUCTIVITY_ASSISTANT,
        redirect_uri="http://127.0.0.1:8765/api/mcp/oauth/callback",
        google_client_id=CLIENT_ID,
        google_client_secret=CLIENT_SECRET,
    ),
)
```

## Notion

The easiest UI flow is:

1. Start `memorizz ui` and open **Connectors**.
2. Select **Connect** on Notion and tick the agents that should use it.
3. Approve access in Notion. Connectors lists its tools when you come back.

The preset uses Notion's hosted endpoint:

```text
https://mcp.notion.com/mcp
```

Notion supports OAuth and integration tokens. For an integration token, select
**Bearer token / PAT** instead of OAuth and paste the token; the secret is
encrypted outside the agent record. See Notion's
[MCP client guide](https://developers.notion.com/guides/mcp/build-mcp-client)
and [connection guide](https://developers.notion.com/guides/mcp/get-started-with-mcp).

CLI OAuth: in the `memorizz` chat, `/connect notion` connects Notion for your
account, switches it on for the agent, opens Notion's sign-in and gives the
agent Notion's tools once you allow access. On another agent, `/connect notion`
only switches it on. The same works from a shell:

```bash
memorizz connectors add notion
memorizz connectors login notion
memorizz connectors test notion
```

The terminal login opens a browser and finishes on its own when you allow
access. The preset's callback is `127.0.0.1:8765`, the same port as
`memorizz ui`: if nothing is listening there, the CLI catches the callback
itself; if the UI is running, the UI passes it back to the terminal. Only an
older UI cannot: its page reports that the OAuth state is invalid or expired,
and the terminal asks you to paste the address from the browser's address bar. Sign-in may take up to ten minutes before the connection gives up.

Notion's desktop app exposes no content to macOS Accessibility, so
[desktop control](../desktop-control/index.md) cannot read it; use this
preset for Notion.

### Page snapshots

An agent with an MCP connection has one more tool, `send_page_snapshot(url,
title, summary)`. It calls it after it creates or changes a page, and the
local UI shows the page in the reply: title, properties and the first blocks
(headings, text, to-dos, tables, sub-pages), with a link to open it.

- A Notion page is read when the snapshot is taken, through the agent's own
  Notion connection (`notion-fetch`) or, when `NOTION_TOKEN` is set, with
  that integration token. The snapshot shows what is on the page, not the
  model's account of it.
- The snapshot goes to the person and is stored with the turn's trace. The
  model is told only that it was shown, with the page's title.
- A page that cannot be read (Notion signed out, or the token has no access)
  and a page on any other site are shown as a link with the title and
  summary the agent gave, and the card says the page was not read.
- In the SDK the snapshot is the `display` of the tool's result, of kind
  `page_snapshot`, on the `tool.completed` stream event.

## Google Calendar

Google Calendar MCP is currently a Google Developer Preview. Before connecting,
enable the Calendar API's MCP server and create an OAuth web client in the same
Google Cloud project. Register the exact redirect URI shown by the Memorizz UI,
normally:

```text
http://127.0.0.1:8765/api/mcp/oauth/callback
```

Then select **Connect** on Google Calendar, enter the OAuth client ID and
client secret, and sign in. The connector uses:

```text
https://calendarmcp.googleapis.com/mcp/v1
```

CLI setup:

```bash
memorizz connectors add google-calendar \
  --client-id "$GOOGLE_OAUTH_CLIENT_ID" \
  --client-secret "$GOOGLE_OAUTH_CLIENT_SECRET"
memorizz connectors login google-calendar
memorizz connectors test google-calendar
```

Use Google's [Calendar MCP setup guide](https://developers.google.com/workspace/calendar/api/guides/configure-mcp-server)
for Cloud project, OAuth consent-screen, and access-policy requirements.

## Gmail

Gmail's MCP server is also a Google Developer Preview. Enable
`gmail.googleapis.com` and `gmailmcp.googleapis.com` in the same Google Cloud
project and reuse the OAuth client you made for Calendar (register the same
redirect URI). The preset asks only for `gmail.readonly` and `gmail.compose`,
so the agent can search and read threads and create drafts, but cannot send,
trash or relabel mail. The server itself has no send tool.

```bash
memorizz connectors add gmail \
  --client-id "$GOOGLE_OAUTH_CLIENT_ID" \
  --client-secret "$GOOGLE_OAUTH_CLIENT_SECRET"
memorizz connectors login gmail
```

Google lists tools without sign-in and asks for it only on a call, so
**Authorize** starts sign-in with a read-only call (`list_labels` for Gmail,
`list_calendars` for Calendar). MemoRizz requests exactly the scopes configured
on the connection, never the wider set a server advertises.

## Local and custom servers

Add a local SDK server without a shell:

```bash
memorizz mcp add local-files \
  --transport stdio \
  --command uvx \
  --arg mcp-server-filesystem \
  --arg /absolute/allowed/path
```

To let an agent operate the apps on a Mac, `memorizz desktop connect` adds a
local server of this kind; see [Desktop Control](../desktop-control/index.md).

MemoRizz needs version 2 of the MCP Python SDK (`mcp>=2.0.0,<3.0.0`). A server
you write and run in the same Python environment must use it too: SDK 2 has
no `mcp.server.fastmcp`, so a server written with `FastMCP` for SDK 1 fails
there with `ModuleNotFoundError`. Write it with
`mcp.server.mcpserver.MCPServer`, or run it in an environment of its own; a
server in another process can use any SDK version.

Add a custom remote server:

```bash
memorizz mcp add company \
  --transport streamable_http \
  --url https://mcp.example.com/mcp \
  --auth bearer \
  --token "$COMPANY_MCP_TOKEN"
```

In a script, name connectors you've already connected with
`MemAgent(connectors=["notion", "github"])`; see [Connectors](connectors.md#in-code).
For an agent's own server (one no other agent shares), pass its public
configuration when building the agent. Inline secrets are extracted into the
configured credential store:

```python
agent = MemAgent(
    model=model,
    memory_provider=provider,
    mcp_servers=[
        {
            "name": "notion",
            "transport": "streamable_http",
            "url": "https://mcp.notion.com/mcp",
            "auth": {
                "type": "oauth",
                "redirect_uri": "https://app.example.com/api/mcp/oauth/callback",
            },
            "require_approval": True,
        }
    ],
)

agent.with_mcp_servers([...])  # replace connections at runtime
```

## CLI reference

```text
memorizz connectors presets
memorizz connectors list [--json]
memorizz connectors add SERVICE|NAME [--client-id ID] [--client-secret S] [--token T] [--url URL] [--agent AGENT] [--no-enable]
memorizz connectors login|logout|test|remove NAME
memorizz connectors enable|disable NAME [--agent AGENT]
memorizz connectors adopt
memorizz mcp list [--json]
memorizz mcp search QUERY [--limit N] [--json]
memorizz mcp add NAME [--preset SERVICE] [connection/auth/policy options]
memorizz mcp remove NAME
memorizz mcp status [NAME] [--json]
memorizz mcp login NAME
memorizz mcp logout NAME
memorizz mcp test NAME
memorizz mcp tools|resources|prompts NAME
memorizz mcp call NAME TOOL --arguments '{"key":"value"}'
memorizz mcp approvals [--status pending]
memorizz mcp approve PROPOSAL_ID --approver OPERATOR_ID
memorizz mcp resume PROPOSAL_ID
memorizz mcp reject|cancel PROPOSAL_ID --approver OPERATOR_ID
memorizz mcp serve [--transport stdio|streamable-http]
```

## Interpreting hosted connection tests

Hosted MCP reachability and authorization are separate states:

- `authorization_required` proves that the endpoint was reached and issued an
  authentication challenge; it does **not** mean OAuth succeeded;
- some servers expose discovery before login, so a tool count can be available
  while a protected call still returns `authorization_required`;
- `approval_required` is MemoRizz's local durable mutation gate and is distinct
  from the remote server's OAuth grant;
- a successful production test requires an operator-owned OAuth grant followed
  by an actual permitted read call. Notion/Google credentials cannot be
  manufactured by a package test suite.

For release validation, cover unauthenticated, OAuth-required,
approval-required, and successful paths. Use a dedicated test workspace and
Google Cloud project for the successful path, and never store refresh tokens in
fixtures or agent JSON.

## Security and reliability defaults

- Bearer tokens, OAuth client secrets/tokens, custom headers, and stdio
  environment values are encrypted with Fernet in `~/.memorizz`; the public
  agent configuration stores only names and credential references.
- Set `MEMORIZZ_MCP_ENCRYPTION_KEY` to a stable Fernet key in containers or
  multi-instance deployments. Back up the key separately; tokens cannot be
  recovered without it.
- Remote connections require HTTPS and reject private, loopback, link-local,
  reserved, and rebinding/redirect destinations by default. Use
  `allow_private_network` only for an intentional local service.
- `MEMORIZZ_MCP_HOST_ALLOWLIST` restricts remote destinations with comma-separated
  host patterns. `MEMORIZZ_MCP_STDIO_ALLOWLIST` similarly restricts executable
  names or paths.
- Safe discovery/read operations use bounded exponential retries. Tool calls
  that may mutate external systems are never retried automatically.
- Tool allow/block lists are enforced locally. A mutating call creates a
  durable proposal instead of accepting a model- or caller-controlled Boolean.
  A host operator approves or rejects it with an audited identity and then
  resumes the exact stored call. Proposals expire and are single-use.
- Responses are bounded by `max_result_bytes` (2 MB by default), timeouts are
  configurable, and tool-call audit records contain argument hashes rather than
  argument values.

For hosted deployments, implement the `CredentialStore` protocol with your
cloud secret manager and pass it to `MCPClientManager`. Run OAuth callbacks on a
stable HTTPS origin and register that exact redirect URI with each provider.
