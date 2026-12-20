# Local UI Guide

Streaming is now the default delivery path. See the
[streaming contract, defaults and compatibility modes](../guides/streaming.md)
for the SDK event iterator, CLI opt-out, UI lifecycle and opt-in MCP answer events.
Full-answer completion validators still buffer until acceptance; Python `run()`
retains its complete-string return contract.

The Memorizz local UI gives you a browser-based workflow for connecting to your memory provider, creating/editing agents, running conversations, and inspecting memory state without writing extra code.

![The agent dashboard: runs, success rate, run time, model calls, tokens and spend across every agent, and what needs attention.](../assets/screenshots/dashboard-dark.png)

## What You Can Do

- Connect to Oracle, MongoDB, or filesystem providers.
- Create, edit, favorite, and delete agents.
- Run agents in Playground with streaming responses.
- Launch and govern Codex, Claude Code, OpenHands, and native MemAgent tasks
  through the Agent Harnesses operator console.
- Configure Browser Use per agent and approve/reject exact browser tasks in
  Playground before they execute.
- Create, pause, resume, trigger, inspect, and delete durable scheduled
  automations.
- Connect agents to Notion, Google Calendar, or custom MCP servers, including
  OAuth, encrypted credentials, allowlists, and mutation approvals.
- Inspect memory types (personas, toolbox, conversations, workflows, long-term, short-term, entity, summaries, shared, cache).
- Configure continual learning, choose user or reviewed developer authority
  for newly promoted skills, inspect trajectory gates, and activate/demote
  learned skills.
- Fine-tune the models behind memory (memory routing, embeddings, reranking)
  on data held in the connected provider. The **Models in use** cards show
  whether each fine-tuned version beats what is in use now and its untrained
  base on the same test examples, and swap it in or back with one click.
- Enable the memory-first learning control plane, inspect immutable event and
  artifact counts, compile pending events, and approve reversible forgetting.
- Plan memory retention (a dry run over conversation, knowledge, entity,
  summary and workflow records whose retention decayed), approve it as
  reversible suppression, review suppressed memories and restore them.
- Review run traces by agent and thread.
- Run AgentMemBench, LongMemEval-V2, LoCoMo-Plus, BEAM, MemoryAgentBench, and
  legacy LongMemEval in Evalground.
- Manage runtime keys and defaults in Settings, including the **Forgetting
  mechanism** section (importance rater, recency decay and weights, suppression
  thresholds, reflection). Each agent's form has a *Forgetting (per-agent
  overrides)* group for the same values.
- Create agents from templates (productivity, project management, personal
  finance, research, networking, customer support, writing, study coach) or
  from your own, and see the
  configuration and its Python SDK equivalent as you edit (see
  [Creating agents](#creating-agents)).
- Set the agent's background model (summaries, compaction and consolidation),
  its reranker (Voyage, Cohere, OpenAI Decisions or a fine-tuned one) and its
  memory router under *Model → Memory models* (see
  [Memory routing and reranking](../guides/memory-routing.md)). Under *Memory → Conversation privacy and memory upkeep*
  you can seal conversations, choose where entity facts live, and turn on
  background consolidation.
- Consolidate an agent's memory from *Continual learning → Control plane*:
  plan, review each change, apply it with an approver, undo it later. The
  Playground's *Memory* tab shows how the agent remembers, and the memory
  evolution timeline labels every change a plan made (see
  [Memory consolidation](../guides/memory-consolidation.md)).

## 1. Install UI Dependencies

For local development against this repo:

```bash
pip install -e ".[ui]"
```

For package usage:

```bash
pip install "memorizz[ui]"
```

If you also want all optional integrations (Oracle, MongoDB, sandbox, docs, etc.):

```bash
pip install "memorizz[all]"
```

`memorizz doctor` lists the optional extras and whether each is installed. A
store whose driver is missing names the extra to add, for example
`Oracle needs the oracle extra: pip install 'memorizz[oracle]'`. With a uv tool
install, add the UI too: `uv tool install --force 'memorizz[ui,oracle]'`.

## 2. Start The UI

```bash
memorizz ui
```

Default URL: `http://127.0.0.1:8765`. It opens in your browser once the server
is running; `memorizz ui --no-open` (or `MEMORIZZ_UI_OPEN_BROWSER=false`) skips
that, and it is skipped over SSH, in CI and on a Linux machine without a
display. Ctrl+C stops the server at once, even with a page still open.

Optional host/port overrides:

```bash
memorizz ui --host 0.0.0.0 --port 9000
```

### Connect at startup

The UI connects before the first page loads when you name a store:

```bash
# Oracle, read-only. The password comes from ORACLE_PASSWORD, or you are asked.
memorizz ui --backend oracle --dsn localhost:1521/FREEPDB1 --user MEMORIZZ --read-only

# MongoDB. The URI comes from MONGODB_URI, or you are asked.
memorizz ui --backend mongodb --db memorizz

# A FileSystem store
memorizz ui --backend filesystem --path ~/.memorizz/memory
```

Passwords, URIs and tokens are never flags. `--password-env NAME` reads the
Oracle password from another variable, and `--uri-env NAME` the MongoDB URI.

Without flags, the UI connects to the store the environment names:
`MEMORIZZ_BACKEND` plus that provider's own variables (`ORACLE_USER`,
`ORACLE_PASSWORD`, `ORACLE_DSN`; `MONGODB_URI`; `MEMORIZZ_MEMORY_ROOT` or the
CLI's store; `MEMORIZZ_NOTION_DATA_SOURCE_ID` and `NOTION_TOKEN`). Without
`MEMORIZZ_BACKEND`, a complete Oracle login, then `MONGODB_URI`, then
`MEMORIZZ_MEMORY_ROOT`, is used.
`--no-connect` or `MEMORIZZ_UI_AUTO_CONNECT=false` starts on the connect page
instead. Connecting at startup uses the same code as the connect form. If it
fails, the UI still starts and the connect page shows why.

### The Mac app

[MemoRizz.dmg](https://memorizzwebsite.vercel.app/downloads/MemoRizz.dmg)
(also the *Download for Mac* button on the website) holds `MemoRizz.app`,
which shows the local UI in its own window, for macOS 13 or later on Apple
silicon or Intel:

- On launch it shows the UI already running on port 8765, or runs
  `memorizz ui` and shows it once it answers. Quitting stops the server it
  started; one it found running is left alone.
- Without MemoRizz installed, it offers to install it with uv
  (`uv tool install --python 3.12 'memorizz[ui,mcp]'`, installing uv first
  when needed).
- Links to other sites open in your browser, downloads go to `~/Downloads`,
  and *View → Show Server Log* opens `~/Library/Logs/MemoRizz/ui.log`.
- `MEMORIZZ_UI_PORT` picks another port and `MEMORIZZ_APP_COMMAND` the
  `memorizz` to run.

The app is signed but not yet notarized by Apple, so the first launch is
blocked: open *System Settings → Privacy & Security* and choose *Open Anyway*.
To build it yourself, run `packaging/macos/build.sh` (see
`packaging/macos/README.md`).

## 3. Connect To A Memory Provider

When the UI is not connected, it opens the `/connect` page.

The header on every page shows the connection: the provider and a short target
such as `user@host:1521/FREEPDB1` (Oracle), `host/database` (MongoDB) or the
store's folder (FileSystem). It never shows a password, token or URI
credentials. Select it to open the connect page.

### Oracle

- Required: `Username`, `Password`, `DSN`
- Optional: `Schema` (defaults to `Username`)
- Example DSN: `localhost:1521/FREEPDB1`

### MongoDB

- Required: `Connection URI`
- Optional: `Database Name` (defaults to `memorizz`)
- Example URI: `mongodb://localhost:27017`

### Filesystem

- Required: `Storage Path`
- The CLI's store is `~/.memorizz/memory` (or `MEMORIZZ_MEMORY_ROOT` when set),
  so the CLI and the UI see the same agents when both use it.

The connect page finds the stores on this computer: the CLI's store and any
other folder under `~/.memorizz` that holds agents, each with its agent count.
Click one to use it. When `MEMORIZZ_BACKEND` is unset, no MongoDB URI or
Oracle login is in the environment and the CLI's store already has agents,
the page starts on FileSystem with that path filled in.
A path that does not exist yet becomes a new, empty store when you connect.

For Oracle embedding consistency across UI, SDK, and evaluations, first run
`memorizz oracle preflight --json`, then set the dimension reported by the
existing schema:

```bash
export MEMORIZZ_DEFAULT_EMBEDDING_PROVIDER=openai
export MEMORIZZ_DEFAULT_EMBEDDING_MODEL=text-embedding-3-small
export MEMORIZZ_DEFAULT_EMBEDDING_DIMENSIONS=384  # example; use preflight value
```

### Embedding check

When the UI connects, it compares the store's vectors with the embedding model
it is set up to search with. It reads the declared size of Oracle's VECTOR
columns, MongoDB's vector index sizes (or one stored embedding per collection),
or one stored embedding per FileSystem store. It also reads the embedding
settings saved with the store's agents, when there are any.

- If the store records one model, its vectors have that size, and the model
  can run here (OpenAI, Ollama or Voyage AI, with its key set), the UI searches
  with it for this session.
- Otherwise the dashboard and the connect page say what differs, for example:
  *This store holds 256-dimension vectors from openai text-embedding-3-small;
  the UI is configured for ollama nomic-embed-text (768). Searches will not
  match until you …*. The header shows **Embeddings differ**.

The check reads only. It never re-embeds anything.

### Read-only mode

`memorizz ui --read-only` or `MEMORIZZ_UI_READ_ONLY=true` makes the UI refuse
every change. Every page shows a **Read-only** badge in the header. Buttons and
forms that would change data (create agent, save, send, run, approve, delete,
rate cards, budgets) are turned off, with a tooltip saying the UI is
read-only. Filters and search still work. The server refuses changes either
way. A read-only UI does not load Oracle's in-database embedding model into
the database.

## 4. Navigation Map

Once connected, the console opens on the playground: a composer where you
pick the agent and the model that answer, with every agent listed below. The
logo takes you back there from any page.

The sidebar is your main navigation. **Playground** is first, above the
groups; the other pages sit under Build, Memory, Connect, Operate and Admin,
and the sidebar folds to icons with the arrow beside the logo. The
**Dashboard** (runs, failures, run time, tokens and spend across every
agent) is the first page under Operate.

- **Agents and Memory types.** Selecting the group's name opens its page
  (the list of agents, or memory) and unfolds its list in the sidebar. The
  arrow at its right only folds and unfolds the list.
- **Who shares a memory.** *Memory types → Shared* lists every memory ID in
  the store with the agents that run in it, the harnesses that ran in it and
  the connected apps that saved to it, most shared first. Open one to see
  which agents may change its records and which only read them, the records
  with who last changed each, the handbooks its agents carry, the tasks a
  coordinator split across its delegates, and who wrote what. The stored
  rows of the coordination boards are one link away, under **Stored
  records**.
- **What each agent is doing.** The agents under *Agents* each carry a
  second line: the step of a reply in progress (*Thinking*, *Running
  find_order*, *Writing a reply*, *Needs approval*) with a pulsing dot, or
  the last message the agent itself wrote in its newest conversation (not
  another agent's, when several share a memory) and how long ago it
  was. Replies streamed by this console are followed live; a run made
  elsewhere shows once its turn is stored.
- **A reply you have not read.** When an agent has replied and you have not
  opened that conversation since, its dot is green and its name is bold.
  Opening the agent's playground reads it and the dot goes back to grey.
  Read marks are kept in this browser, and replies from before it first
  kept track count as read.
- **What each harness is doing.** *Agent harnesses* lists, under its name,
  the harnesses at work and the newest to answer, six at most: a Codex or
  Claude Code session the plugin recorded, or a run started from this
  console, the CLI or an agent. Each row names the harness and the folder
  it works in, then shows the step it is on (*Running Bash*, *Thinking*,
  *Needs approval*) or its last reply and its age. A reply you have not
  opened turns the row green in the same way; opening the run reads it.
  The list unfolds by itself when a harness is working, waiting for
  approval or has a reply to read, and stays as you leave it once you fold
  or unfold it with the arrow. A plugin session shows as working from the
  moment you send it a prompt; one stopped mid-turn, or silent for half an
  hour, goes back to its last reply.
- **A folded group still tells you.** With a list folded, or the sidebar
  folded to icons, a small dot on the group's icon says something in it
  wants a look: amber for an approval, green for a reply to read, the
  accent colour for work under way.
- **Fold the sidebar.** ⌘B on a Mac, Ctrl+B elsewhere, or the arrow beside
  the logo. On a phone the same keys open and close the drawer.
- **Search.** The field at the top of every page (⌘K on a Mac, Ctrl+K
  elsewhere) finds any page, any agent in the connected store and a few
  actions such as *Create agent*. Type to filter, use the arrow keys to move
  and Enter to open. Before you type, it lists the pages you opened last.
- **Where you are.** The top bar names the sidebar group and area of the
  page you are on, such as *Operate / Observability*. Select the area to go
  back to its first page.
- **Keyboard shortcuts.** Press `?`, or the keyboard button in the top bar,
  for the full list, including the shortcuts of the page you are on. Press
  `g` then a letter to open a page:

  | Keys | Page | Keys | Page |
  |---|---|---|---|
  | `g` `p` | Playground | `g` `l` | Continual learning |
  | `g` `a` | Agents | `g` `c` | MCP connections |
  | `g` `h` | Agent harnesses | `g` `k` | Skills |
  | `g` `u` | Automations | `g` `d` | Dashboard (also `g` `o`) |
  | `g` `m` | Memory types | `g` `t` | Observability |
  | `g` `e` | Evalground | `g` `s` | Settings |

  Shortcuts do nothing while you type in a field or while a dialog is open.
- **Waiting for you.** The bell in the top bar counts what needs a person:
  tool calls and harness runs held for approval, consolidation plans and
  persona changes to review, automations whose last run failed and failure
  alerts that are firing. Each item links to the page where you act on it.
- **Switch store.** Select the store name, in the top bar or at the foot of
  the sidebar, to list the FileSystem stores on this computer and connect to
  another one. *Connect to another store or database* opens the connect
  page.
- **First steps.** On a new store the Dashboard lists five steps, from
  creating an agent to scheduling it, and ticks each one as the store fills.
  *Hide* removes the list in this browser.
- **Your name.** Select the person button in the top bar and enter your
  name or email. It is kept in this browser, fills the approver field of
  approval, review and undo forms, and signs your changes in the activity
  log. *Compact tables* in the same menu shows more rows on every table.
- **Activity.** *Admin → Activity* lists the changes made through the UI:
  who, what, which record and when. Filter it, save a view or export it as
  CSV. It records the route and the IDs in it, never message text, form
  values or secrets, and chat messages are not listed. The file is
  `~/.memorizz/audit/ui_activity.jsonl`; set `MEMORIZZ_UI_ACTIVITY_LOG` to
  write it elsewhere.
- **Budget meter.** Once a monthly budget is set on *Usage & cost*, the foot
  of the sidebar shows this month's spend against it on every page.
- **Run drawer.** Select a row under *Recent runs* (Dashboard or
  Observability) to read the run in a drawer; *Open the full trace* goes to
  its timeline.
- **Row menus and export.** The *⋮* at the end of an agent or memory row
  lists its actions. *Export CSV* on a table page downloads the rows shown,
  with the filters applied.
- **Customize the Dashboard.** *Customize* hides or reorders the Dashboard's
  sections, and *Compared with* chooses what its change figures compare
  against. Both choices stay in this browser or in the page's address.
- **Preview pane.** In the playground, a reply containing an HTML page, SVG,
  Markdown, JSON, CSV or a long code block has an *Open preview* button. The
  pane opens beside the conversation with *Preview*, *Code*, *Copy* and
  *Download*. HTML and SVG render in a sandboxed frame that cannot reach
  MemoRizz; scripts in the page run only after you tick *Run this page's
  scripts*.
- **Playground home.** The Playground opens on a message box. Pick the agent
  in the box, type and press Enter: the conversation opens in that agent's
  playground with your message sent. *Open without a message* goes straight
  to the agent, and the agents you used last are listed under *Jump back
  in*.
- **Filters and views.** On a table page, each filter in use shows as a chip
  you can remove. *Views* saves the current filters, sort order and time
  range under a name and applies it again later. Views are kept in this
  browser.
- **Several rows at once.** Tick rows to act on them together: add agents to
  favorites, copy their IDs or delete them; copy or download memory records
  as JSON; compare two runs of one agent from the Dashboard's recent runs.
  Deleting agents removes the agent records only. Their memories,
  conversations and traces are kept.
- **Theme.** The UI follows your system's light or dark setting until you
  choose one with the sun and moon button at the foot of the sidebar
  (Ctrl/⌘+Shift+L). The connect and sign-in pages follow the same choice.
- **Disconnect.** The button beside the theme switch asks before it
  disconnects. Nothing is deleted.

| Section | Route | Purpose |
|---|---|---|
| Playground (home) | `/`, `/playground` and `/agents/{id}/playground` | Interactive chat, thread switching, token/context stats, and per-agent runtime config. [Timers](../guides/automations.md#timers) show as a live card above the chat box. |
| Agents | `/agents` | Browse agents, sort, quick-chat, and jump into edit/playground. |
| Create Agent | `/agents/new` | Start from a template or a blank form; set identity, model, persona, memory, learning, tools and runtime, with a live summary and the Python SDK code. `?template=<key>` opens it filled in. |
| MCP Connections | `/mcp` | Configure/test MCP servers, authorize OAuth, inspect capabilities, and invoke governed tools. |
| Automations | `/automations` | Create schedules, inspect runs, and manage worker-backed agent jobs. |
| Memory Types | `/memory/{type}` | Browse stored memory entries by type (`personas`, `toolbox`, `workflow-memory`, `skillbox`, `conversations`, etc.). Workflows lists every MCP and [desktop control](../desktop-control/index.md) run with its steps. |
| Continual Learning | `/memory/workflows` and `/memory/skills` | Review canonical trajectory classes, run gated distillation, inspect persisted skill authority, and activate/demote skills. |
| Fine-tuning | `/fine-tuning` | Models in use cards (compare, Swap in, Swap back); datasets grouped by job, with test sets; each dataset's Data → Train → Results steps (generation and review, training with live loss curves, the verdict, where it goes wrong, versions compared on the same sets). |
| Model registry | `/fine-tuning/models` | Every model per job: what runs now, each fine-tuned version as a family tree (data, training result and its significance, fixed-set scores, size), failed runs with their errors, and the base models to start from; swap in, rename or delete a version. |
| Learning Control Plane | `/learning-control-plane` | Inspect scoped event/artifact counts, compile pending events, plan/apply reversible forgetting of compiled artifacts, plan/approve/restore reversible suppression of primary memories, and review, approve and undo [persona learning](../guides/persona-learning.md) changes. |
| Agent Harnesses | `/harnesses` | Probe adapters, launch bounded runs, decide exact approvals, cancel work, and inspect verification evidence. |
| Dashboard | `/dashboard` | Runs, success rate, run time, tokens and spend across every agent, each with its change from the period before, plus what needs attention and the memory counts. |
| Traces | `/traces` | Filter/search agents and inspect thread-level trace timelines. |
| Memory Evolution | `/traces/memory-evolution` | Scroll memory versions, inspect actors and origins, and follow explicit branches; also embedded in playground and harness evidence. |
| Evalground | `/evalground` | Run local open-model memory suites, monitor logs, and review run history/results. |
| Settings | `/settings` | Save credentials and defaults, including the Forgetting mechanism section; shows the actual `.env` target, precedence warnings and the active memory provider. Existing clients need reconnection. |

Settings includes Notion credentials, its memory data-source ID and separate
vector backend. For guided access checks or explicitly creating a new Notion
area, use `memorizz notion connect` in a terminal. Saving settings does not
switch the active UI provider or migrate memories: use **Connect** to reconnect.
Restart other CLI/MCP processes to load changed defaults. Tokens are never
prefilled into the page. The shared env writer uses atomic, owner-only POSIX
files; keep them out of version control and review warnings about project
`.env` or exported values overriding your save.

## 5. Suggested First Run Workflow

1. Open `Settings` and add at least `OPENAI_API_KEY`.
2. Create an agent in `Agents -> Create Agent`.
   To evaluate learned procedures, enable **Continual learning**, choose
   **User context** or **Developer instructions**, and keep **Require shadow
   review** enabled. Developer authority cannot be saved without review.
   Enable **Memory-first learning control plane** to use bounded EvidencePack
   retrieval and the operator page.
   Enable **Tool call cache** to reuse the results of repeated calls to tools
   marked cacheable, and to MCP tools their server marks read-only and
   idempotent, for five minutes
   ([Tool call cache](../guides/context-efficiency.md#tool-call-cache)).
   Select **Browser Use** under Browser Control only after installing the
   isolated `browser-use` CLI and configuring its matching LLM key.
3. Open that agent in `Playground`.
4. Send a message and confirm streaming response.
5. Switch to `Traces` to inspect events for that run.
6. Review memory entries under `Memory Types` (especially conversations/summaries/cache).
7. Open `Learning Control Plane` to inspect the same scope and its compiler or
   forgetting state.
8. Open `Agent Harnesses` to inspect local adapter readiness or launch a
   bounded repository task. Direct edits pause until a host operator approves
   the exact envelope.

## Creating agents

**Agents → Create agent** starts with the templates. **Use template**
fills in the form below it: name, instruction, persona, and the settings that
template needs; the templates fold away and a banner names the one in use.
Nothing is saved until you select **Save agent**, so review and change
anything first. **Start blank** clears it again.

| Template | What it sets up |
|---|---|
| Personal productivity assistant | Gmail, Google Calendar and Notion over MCP; drafts but never sends. |
| Project management assistant | Runs projects in your Notion over MCP: a tasks database with a kanban board, timeline and per-person views, sprints, a RAID log and status reports. Asks before every change, shows a snapshot of each page it makes, and has learning on. |
| Personal finance assistant | Budgets, bills and savings goals with the arithmetic shown; background consolidation keeps figures current. Gives general information, not investment advice, and never stores card or account numbers. |
| Research assistant | Web search with citations when a Tavily, Firecrawl or Exa key is set; tool-result cache. |
| Networking agent | Reads your public profiles and posts, represents you to other agents (in the Simuground, say), remembers who it met and suggests who to follow up with. Says it is an AI, makes no commitments and never sends anything itself. Web search, memory routing and prospection at Low (it proposes, you decide) on. |
| Customer support agent | Answers from the knowledge base; every conversation sealed, so one customer's details never reach another; no automations. |
| Writing partner | Drafts and edits in your voice and learns your style. |
| Study coach | Explains, quizzes and brings back what you got wrong. |

A template with MCP connections attaches them when you save the agent, then
opens MCP Connections so you can sign in to each one.

**Save as template**, at the bottom of the create and edit forms, keeps the
form's settings as a template of your own: instructions, persona, model, and
the memory, tool and runtime settings. Connections made from the Notion, Gmail
and Google Calendar presets carry over without their sign-ins. Memory IDs,
delegates, file paths, WhatsApp, other MCP servers and any key or token in the
advanced LLM config are left out. Your templates are JSON files in
`~/.memorizz/agent-templates/` (or `$MEMORIZZ_HOME/agent-templates/`),
readable only by you, and show on the create page marked *Yours*, with
**Delete**. Saving under an existing name replaces that template.

The form is grouped into Identity, Model, Persona, Memory, Learning, Tools &
integrations, Runtime & orchestration, Automations & channels, and
Observability; each section's header shows what is set in it. Observability
says whether the agent is traced and whether its traces are also sent to
Sentry; an agent that sends them there links to Sentry from the Agents page
and its playground (see
[Observability Providers](../guides/observability-providers.md)). Beside the form, an overview lists
the sections, summarises the configuration (models, memory types, whether
conversations are sealed, consolidation, integrations, limits), and shows the
same agent as Python SDK code. Select **Expand** to read it full width, or
**Copy**. API keys never appear in it; the code reads them from the
environment.

## Agent Harnesses in the UI

![The harness dashboard: launch a task, see which harnesses are ready, and follow plans and comparisons.](../assets/screenshots/harnesses-dark.png)

The `/harnesses` page is an operator surface, not a vendor terminal emulator.
It shows adapter capability probes, bounded launch controls, durable runs and
events, token/cost data when the adapter reports it, workspace changes, host
verification, and pending exact-envelope proposals. `MEMORIZZ_UI_READ_ONLY=true`
blocks launches, cancellation, approval, rejection, and resume endpoints.
The `memagent` adapter runs a saved agent: pick one, or MemoRizz uses the one
you last ran a harness with (native execution never wins automatic routing).
A workflow's stages are listed top to bottom on a numbered rail; open one for
its full answer, its trace and the memory it used.
Running items spin and update in place; select a run to see its trajectory, and
**Continue** keeps talking to the same harness with the run's setup. Filter the
runs by task, harness, MemAgent name or ID, and tick two to four runs for
**Compare selected**: their facts, timelines and steps side by side, including
two MemAgents (for example the same agent with and without a tool cache).
Codex and Claude Code sessions run with the MemoRizz plugin appear here too,
marked *plugin session*, with their full trajectories (see
[See each session's trajectory](../guides/coding-agent-plugins.md#see-each-sessions-trajectory)). See
[Local UI in the meta-harness guide](../guides/meta-harness.md#local-ui).

Agent create/edit forms can persist `runtime` mode, where an external harness
owns the full turn, or `delegate` mode, where MemAgent receives governed
specialist tools. See the
[Memory-First Meta-Harness guide](../guides/meta-harness.md).

## Browser control in the UI

Install Browser Use and its Chromium outside the MemoRizz environment:

```bash
uv tool install --python 3.12 browser-use
browser-use install              # downloads Chromium
```

In **Settings -> Browser Control**, choose the Browser Use LLM provider/model,
set allowed/prohibited domains, and configure step and wall-clock limits. API
keys are stored in the shared MemoRizz environment file; agent records retain
only secret-free policy. Browser control remains disabled for an agent until it
is selected in the create/edit form or Playground.

When the model requests `browser_control`, or any other tool that needs
approval, Playground opens a dialog with the tool, the policy reason and the
exact arguments (the full JSON and its digest are one click away). **Allow
once** consumes that single-use proposal and resumes the turn; **Don't allow**
prevents execution. **Allow, and don't ask again** also lets that tool's later
calls by this agent run without the dialog until the tab is closed: each call
is still approved and recorded on its own, and **Ask me again for this tool**
on its card turns the question back on. Closing the dialog decides nothing;
the card in the conversation reopens it with **Review and decide**. A
model-visible `approved` or `confirm` field does not exist.

See the [Browser Control guide](../browser-control/index.md).

### Gemini models

Choose **Google Gemini** as the provider (the key goes in **Settings →
Google Gemini API key**, saved as `GEMINI_API_KEY`) and pick a model. The
provider is offered everywhere a model is chosen: the create and edit form,
the background model, the playground's **Settings** tab and its model
picker, the default agent model in Settings, the coding model of a
self-aware agent and the model that refines shared harness memory. See
[Model providers](model-providers.md#google-gemini).

### Liquid AI models (LFM3)

Choose **Liquid AI (LFM3)** as the provider (the key goes in **Settings →
Liquid AI API key**, saved as `LIQUID_API_KEY`) and pick a model; LFM3 1.7B
is the default. It is offered as a chat model, a background model, the
default agent model and the model that refines shared harness memory.
Without a Liquid key the same model is on **Ollama** as `lfm3:1.7b` and on
**OpenRouter** as `liquid/lfm-3-1.7b`. Liquid's d1 decision models are under
**Model → Memory models → Decision model**, and LFM3 1.7B is a base model on
the **Fine-tuning** page. See
[Model providers](model-providers.md#liquid-ai-lfm3).

### Models on OpenRouter

Choose **OpenRouter** as the provider (the key goes in **Settings →
`OPENROUTER_API_KEY`**) and type or pick any model name it serves. A
**Routing** group appears below the model, on the create and edit form and in
the playground's **Settings** tab: fallback models, which providers to prefer,
allow or avoid, the most to pay, and whether to use only providers that do
not keep prompts. Empty fields mean OpenRouter's defaults. The same rules can
be set from Python; see
[Model Providers](model-providers.md#openrouter-and-other-model-gateways).

### Playground settings

The **Settings** tab of the playground is six groups: Model, Web and tools,
Memory, Instruction and persona, Self-awareness, and Automations. Each header
says what is set now, for example *Web search: Exa · Code: off · Browser:
off*, so you can read an agent's setup without opening anything. Open a group
to change it and select **Save Config**. A group marked *Needs attention*
holds a setting that cannot work as chosen, with the reason inside.

The code sandbox menu separates **Default (from Settings)**, which follows
the console-wide default, from **None (disabled)**, which turns code
execution off for this agent whatever the default is.

### Memory across conversations

Each conversation in the playground's list has a memory of its own. By
default a chat still knows about the others: before each reply the agent is
given a short list of its other recent conversations (how each opened, when
it was last active and what was last asked), and what was said in them can be
recalled when it is relevant. So a new chat can answer "what have we been
talking about?" and pick up an earlier subject.

To keep each conversation on its own, turn off **Settings → Memory → Across
conversations** for that agent. An agent with sealed conversations (set under
*Conversation privacy* on its page) never crosses, in either direction.

**Settings → Memory → Also read these memories** names memories outside the
agent's own conversations, one ID per line: a team's shared memory, say.
Every chat then recalls their conversations and entity records, marked with
the memory they came from, and never writes to them. It is read only while
**Across conversations** is on. The Overview's *How this agent remembers*
lists them under **Also reads**.

The list covers every conversation shown for the agent, including ones made
from the CLI, the SDK or Simuground. From Python, the same reach is
`RetrievalPolicy(also_recall_from=[...])`, passed to `agent.run`; only name
memories that belong to the same person.

### Self-aware agents

An agent that can read and change its own code shows a **Self-aware** chip
beside its model in the playground (with the version of its source it is on,
such as *Self-aware · v2*), a row in the Dashboard's Agent card, and a pill in
the agent list. Each opens the agent's source page; see
[An Agent's Own Source](../guides/self-source.md).

## Playground conversations

- **A store with no agents:** the playground, which is the console's home,
  opens on a first-run view. Type a message and MemoRizz makes an agent
  named Assistant on your default model, with conversation, knowledge and
  entity memory, then opens the conversation with the message already sent.
  Below it are a few templates to start from and the five first steps. If
  the default model's key is not set, the page names the variable to add
  (for example `OPENAI_API_KEY`) instead of a composer. The default model
  comes from `MEMORIZZ_DEFAULT_LLM_PROVIDER` and `MEMORIZZ_DEFAULT_LLM_MODEL`.
- **Starting from the playground home:** `/playground` opens on a composer.
  Pick the agent and, beside it, the model that answers: the agent's own,
  another its provider offers, or one you type. Another model applies to the
  conversation that opens and is not saved on the agent. **Create agent** is
  at the top right.
- **Answered by a harness:** the composer's **Answered by** control picks
  who answers the conversation: the agent's own model, or a ready harness
  (Codex, Claude Code, Droid, pi, Hermes, DeepSeek) and optionally its
  model. The choice is kept per conversation in the browser and is never
  saved on the agent. MemoRizz still supplies the conversation's memory, the
  trace and approvals, and the harness reads and writes that conversation's
  memory only.
    - A harness turn is shown as a job: who is working, for how long, each
      step as it happens, **Open run** and **Stop**. When it ends the steps
      fold away under the answer, and a stored answer keeps a line with
      **Open run** and **Memory it used**.
    - It works in a folder of the conversation's own, read-only and without
      web access, until you allow more in the inspector under the harness's
      access: a project folder, edits and web access, with your name as the
      approver.
    - A turn carries on if you reload or close the page; reopen the
      conversation and it is shown again, still working. **Stop** is what
      ends it.
    - Live voice is turned off while a harness answers, since a turn can
      take minutes.
- **What a tool found:** a web search shows the pages it found in the
  reply. With Exa, a webset shows as a table that fills in while it is
  built, with **Save to memory**, **CSV** and **Open in Exa**, and a monitor
  shows its schedule and latest run. See
  [Websets and Monitors](../internet-access/providers.md#websets-and-monitors).
- **Signing in to a connected app:** when one of the agent's connected
  apps (Notion, Gmail, Calendar) is not signed in, a bar above the message
  box says so and has the **Sign in** button. The sign-in opens in its own
  window, so the conversation stays open; once it is done the bar goes and
  you can ask again. A reply that needed the app carries the same button.
- **A page the agent made:** an agent with an MCP connection can show a
  snapshot of a page it created or changed. A Notion page is read as it is
  at that moment (title, properties and the start of its content) and shown
  as a card with **Open in Notion**; it stays in the conversation when you
  come back to it. See
  [Page snapshots](../guides/mcp-connectivity.md#page-snapshots).
- **From a reply to its trace:** each finished step of a reply, such as
  *Used internet_search*, opens that step's own row in Traces. The line
  under a reply has a **Trace** link for the whole turn, and the rows of a
  stored turn's activity each have **Open in Traces**.
- **Stop a reply:** while a reply streams, the send button turns into a red
  stop button; click it or press Esc. The partial answer is kept.
- **Rename or delete:** hover a conversation in the left pane. The pencil
  renames it in place (Enter saves, Esc cancels; an empty name goes back to
  the first question). The bin asks for confirmation, then deletes the
  conversation's messages, summaries and tool logs for this agent. Run
  traces stay on the Traces page.
- **Rename the agent:** click its name at the top of the chat, type the new
  name and press Enter (Esc cancels). The agent list and the CLI show the new
  name too; in the CLI, `/name` does the same.
- **Watch the CLI live:** when you chat with the same agent in the CLI
  (`memorizz` or `memorizz run`), each turn appears in the open playground as
  it streams: your question marked "Sent from the CLI", the tools it uses and
  the answer as it is written. Once the turn ends the stored conversation is
  shown. A turn in another conversation shows a notice with a button to open
  it. The CLI writes its running turns to `~/.memorizz/live/` (removed after
  an hour), so this works when the UI and the CLI share a machine and
  `MEMORIZZ_HOME`.
- **Watch delegates work:** when the agent hands parts of a request to its
  delegates, each one gets a row in the reply: its name and harness, what it
  is doing now, how long it has worked, and when it ends, done or failed with
  the reason. A harness delegate's row links to its run on Agent Harnesses
  and has a live log of its commands and their output, tool calls, file edits
  and messages, read from the run's record while it works. A crew run from
  the CLI shows the same rows in the open playground.
- **Settings:** the Save button stays at the bottom of the Settings tab and
  shows "Unsaved changes" once you edit a field.

## Enabling what an agent can't do yet

When a question needs something the agent lacks, such as web search, email,
calendar, notes, running code or a browser, the playground shows a card under
the reply instead of letting the model improvise. The card is built from the
agent's live configuration each time it appears, so it only offers what is
actually missing:

- **Web search:** use Tavily or Firecrawl in one click when its key is already
  set, or paste a key (saved like the Settings page, in `~/.memorizz/.env`);
  or find a search server in the MCP Registry.
- **Email, calendar, notes:** connect Gmail, Google Calendar or Notion; if a
  connection exists but is not signed in, sign in from the card and return to
  the playground.
- **Run code, browser:** a link to the agent's settings.

Once something is enabled the card offers **Ask again**. The agent also lists
what it cannot do in its instructions and calls `request_capability` rather
than claiming it can or can't.

## MCP in the UI

Open **MCP Connections** and select an agent. Presets are available for Notion,
Google Calendar, and local stdio servers. Bearer tokens, OAuth client secrets,
custom header values, and stdio environment secrets move to the encrypted
credential store rather than agent JSON. Use **Test**, **Tools**, **Resources**,
and **Prompts** to inspect a connection; mutating tool calls enter the same
durable approval lifecycle.

The page also shows commands for exposing MemoRizz itself as a local stdio or
authenticated Streamable HTTP MCP server. See the
[MCP Connectivity](../guides/mcp-connectivity.md) and
[MemoRizz MCP Server](../guides/mcp-server.md) guides.

For developer authority, an activated skill is sent as a native developer
message to OpenAI and through Anthropic's top-level system parameter. Only
application-owned, reviewed skills should use it; system policy and live tool
results remain higher-trust inputs. See the
[Continual Learning guide](../guides/continual-learning.md).

## Evalground Requirements

The five memory-suite adapters require a running Ollama daemon for local
`nomic-embed-text` embeddings and an official dataset path. The default Ollama
reader (for example, `qwen2.5:3b`) uses no external API. Selecting an OpenAI
reader keeps memory and embeddings local but requires `OPENAI_API_KEY` and
records an estimated token cost. Neither route requires Oracle. The legacy
LongMemEval option still requires an Oracle connection, `OPENAI_API_KEY`, an
agent, and its downloaded dataset files.

## Security Notes

- The local UI is intended for development/local usage.
- Default bind is localhost (`127.0.0.1`).
- Authentication is disabled by default, but built-in token login and signed
  sessions are enabled when `MEMORIZZ_UI_AUTH_TOKEN` is set.
- Avoid exposing the UI directly on public networks.
- Browser actions can change external systems. Keep approval enabled and use a
  narrow domain allowlist for production agents.

For an operator deployment, use a read-only database identity and configure
authentication, a separate session secret, secure cookies behind HTTPS,
redacted or metadata-only trace content, and audit logging. See
[Observability and Trace Inspection](../observability-ui.md) and
[Configuration and Secrets](../reference/configuration.md).

## Troubleshooting

### UI Fails To Start

- Confirm UI extras are installed: `pip install "memorizz[ui]"`
- If using editable install, reinstall dependencies: `pip install -e ".[ui]"`

### Connection Errors

- Oracle: verify DSN/user/password and Oracle client requirements.
- MongoDB: verify URI and DB permissions.
- Filesystem: verify the path is writable.
- A missing driver names its extra, for example
  `pip install 'memorizz[oracle]'`. Run `memorizz doctor` to see every extra.
- If the UI did not connect at startup, the connect page says why.

### Port In Use

Start on a different port:

```bash
memorizz ui --port 9000
```
