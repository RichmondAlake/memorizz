# Memory Manager

After each turn, something has to decide what the user just said is worth
keeping. By default that is the agent's background model, prompted to extract
facts. A **memory manager** is a small language model fine-tuned for that one
job. It reads the turn beside the memories already stored and writes memory
operations: store this, change that one, forget that one, ask the user.

It is not a [decision model](decision-models.md). A decision model answers a
closed question with a probability. A memory manager writes the operations
themselves, and code checks each one before anything is stored.

The manager is off until you name one. Without one, nothing changes.

```python
from memorizz import MemAgent
from memorizz.llms import Liquid
from memorizz.memagent.memory_routing import MemoryRoutingConfig

agent = MemAgent(
    model=Liquid("lfm3-1.7b"),
    memory_provider=provider,
    decision_model="d1",
    memory_manager="~/models/memorizz-memory-manager-v2-lfm3",
    memory_routing=MemoryRoutingConfig(
        enabled=True, extraction_gate=True, dedupe_writes=True
    ),
)
```

That agent answers with LFM3, asks the `d1` decision model whether a message
holds anything worth keeping, and hands the messages that do to the memory
manager.

## Choose the manager

| `memory_manager=` | Runs |
|---|---|
| a folder path | A merged model on this machine, loaded with torch and transformers (`memorizz[finetune]`). LFM3 1.7B takes about 3.5 GB and 10 seconds to load on first use, then about a second a turn on a laptop GPU |
| `"finetuned"` | The manager swapped in on the Fine-tuning page. A new version is picked up on the agent's next turn |
| `"finetuned:<run id>"` | One version trained in this store |
| an LLM provider, or its config | That model, prompted with the manager's instructions. Useful as a baseline; an untrained LFM3 gets about one turn in seven right |
| a function `(system, prompt) -> str` | Your own model. It is saved by name, so pass it again when the agent is loaded |

`agent.with_memory_manager(...)` sets it on a built agent, and the builder
has the same method. The setting is saved with the agent. On the agent form
it is *Model → Memory models → Memory manager*.

A feature can take its own manager or opt out:

```python
MemoryRoutingConfig(manager=False)          # turns stay on the background model
ConsolidationConfig(manager="finetuned")    # consolidation uses the one in use
```

`None`, the default, follows the agent's `memory_manager`.

## Where it runs

1. **The extraction gate** drops a message with nothing to keep before any
   model reads it, as before, while the user has no stored memories. Once
   they have some, the manager reads every message. The gate asks whether a
   message holds something worth keeping, and "please forget that I have a
   dog" does not; nor does "the weather here in Glasgow is awful" when
   memory says Bristol. Measured with `d1`, the gate would have dropped
   three of five forget requests and both remarks that disagreed with
   memory. When the manager gives no usable reply to a message the gate
   judged empty, the background model is not asked either.
2. **After each turn**, the manager reads the message where the background
   model's fact extraction ran before. This happens off the turn, so replies
   are not slower.
3. **Write dedupe** is unchanged.
4. **The chat model's own write tools are withdrawn**, so the manager is
   the one writer (see [What to keep in mind](#what-to-keep-in-mind)).
5. **In [memory consolidation](memory-consolidation.md)**, the manager
   reviews the user's own record: which memories say the same thing, which
   one of two that disagree is newer, which old events can become one
   summary. The background model still reviews every other entity.

When the manager cannot run, or its reply is not valid JSON, the background
model does that turn as it would have without a manager. The agent logs the
reason once.

## What it reads and writes

The manager is shown today's date with its weekday, the user's active
memories under short ids, and what the user wrote:

```
<today>2026-04-20 (Monday)</today>
<existing_memories>
[{"id": "m1", "type": "semantic", "content": "Lives in Leeds"},
 {"id": "m2", "type": "episodic", "content": "Ran a 10k (on 2026-04-12)"}]
</existing_memories>
<latest_turn>
user: I did my first half marathon last Saturday
assistant: Good to know.
</latest_turn>
```

The `assistant:` line is not the assistant's reply. Every turn carries the
same neutral line, in training and in use, for two reasons measured on the
v2 model:

- A real reply repeats what the assistant remembers ("your first half
  marathon, right here in Bristol"). Shown that, the model stored the
  repetition as new facts and took time words from it: five wrong
  operations in five turns of a live agent, none with the neutral line.
- In generated examples the reply gives the answer away. "Sorry about that,
  fixed." follows every correction and "That's nice to hear." every remark
  about someone else, so a model shown the reply learns to read it and not
  the message.

The reply is still saved with the logged call. A model trained on real
replies sets `reads_reply` to true in its manifest.

It answers with JSON only:

```json
{"operations": [{"op": "RETAIN", "type": "episodic",
                 "content": "Ran their first half marathon",
                 "when": "last Saturday"}]}
```

| After a turn | Means | Becomes |
|---|---|---|
| `RETAIN` semantic | A new fact about the user | An entity fact on the user's record |
| `RETAIN` episodic | Something that happened | An entity fact of kind event, dated |
| `RETAIN` procedural | A standing instruction ("keep answers short") | A procedure, as the background model's extraction files them |
| `REFINE` | A stored memory changed or was wrong | The value is replaced; the old one stays in its history |
| `FORGET` | The user asked to forget one | The fact is retired: hidden from recall, kept, restorable |
| `ASK_USER` | The message disagrees with a stored memory without saying anything changed | A question is queued; nothing is written |
| `NOOP` | Nothing to keep | Nothing |

| In consolidation | Means | Becomes |
|---|---|---|
| `MERGE` | Two or more memories say the same thing | One fact; the others retired |
| `RESOLVE` | Two memories disagree and one is newer | The newer one stands; the older retired |
| `SUMMARISE` | Several old events | One summary event from the first date; the events retired |
| `NOOP` | Nothing to tidy | Nothing |

Consolidation operations become steps in a dry-run
[consolidation plan](memory-consolidation.md), so they wait for approval like
any other and an applied plan can be restored. Nothing is deleted on either
path.

### Dates are worked out in code

The model never writes a date. It copies the user's time words into `when`
("last Saturday", "the day before yesterday", "3 March"), and
`memorizz.memory_manager.resolve_when` turns them into a date against the
day of the turn. "I did my first half marathon last Saturday", said on
Monday 20 April 2026, is stored as an event on 2026-04-18. Words that name
no day ("recently") are kept as said, with no date. Time words that are not
in the user's message are dropped and the event is stored without a date.

### What code checks

Every operation is checked before it is carried out. A skipped operation is
logged with its reason and the rest of the reply still applies.

- An operation naming an id the model was not shown is skipped.
- One change per memory per pass: the first wins, later ones are skipped.
- `MERGE`, `RESOLVE` and `SUMMARISE` need at least two different memories.
- An operation missing a field, or of an unknown type, is skipped.
- A `RETAIN` that repeats a stored memory, or shares no words with the
  message, is skipped. So is a `REFINE` whose new value shares no words
  with the message, or is the value already stored.
- Time words that are not in the message are dropped: the event is kept
  without a date.
- A `REFINE` leaves a pinned value as it is. A `FORGET` is the user's own
  request, so it retires a pinned value too.

## Questions it asks

"The weather here in Glasgow is awful", from a user stored as living in
Leeds, might be a visit or a move. The manager asks instead of guessing:

```python
for question in agent.memory_questions():
    print(question["question"], "| stored:", question["memory"]["content"])

agent.answer_memory_question(question_id, "Lives in Glasgow (previously Leeds)")
agent.answer_memory_question(other_id)   # keep the memory as it is
```

In the console, open questions are counted on the bell in the top bar and
answered on *Continual learning → Control plane → Memory manager*, which also lists
the manager's latest calls with what it wrote and what was skipped.

## In the playground

An agent's playground names its decision model and its memory manager on
the *Overview* tab, under *Agent*: the model, what the decision model is
asked (extraction gate, read routing, dedupe and so on), and a link to what
the manager wrote.

Each turn lists what the two models did. Under a reply that has just
arrived:

```text
Decision · read routing: episodic 0.57 · semantic 0.36 · procedural 0.02
Decision · extraction gate: durable 0.99 · kind: event 0.98
Memory manager: RETAIN episodic · applied
```

The extraction gate and the memory manager work once the reply is out, so
their rows arrive a few seconds after it (longer on the first turn of a
process, when a local model loads; that load is its own row). While the
manager works the list says so. Each row opens that step in Traces.

A turn read back from the conversation has the same steps in its *Agent
activity*, after the turn's own: the model, what it answered and how long
it took, marked *after the reply* where that applies. The summary line
counts them: `3 model calls · 2 decisions · memory manager: RETAIN`.

The trace keeps operation names, the kind of memory and what code did with
each (`REFINE semantic · skipped · the value did not change`), never a
memory's text. The text is on the Control plane's *Memory manager* panel.

## The model ships with its prompts

A manager is trained on exact instructions and an exact layout, so they
travel with the weights. `memorizz_manager.json`, beside the model, holds
both system prompts, the layout name, the output schema, whether the model
reads the assistant's reply, and the generation settings (reasoning off, no
sampling, repetition penalty 1.1, 320 new tokens). A folder without the file is read as the version MemoRizz ships
prompts for. The Fine-tuning page writes the file for every model it trains.

```python
from memorizz.memory_manager import MemoryManager

manager = MemoryManager.load("~/models/memorizz-memory-manager-v2-lfm3")
reply = manager.turn(
    "I'm Leila and I live in Bristol",
    memories=[],
    today="2026-04-20",
)
for checked in reply.checked:
    print(checked.status, checked.op)
```

`manager.turn` and `manager.consolidate` write nothing. They return the
operations with what the checks would do to each.

## Train one

The Fine-tuning page trains a manager from a dataset it builds with you. The
default base is `LiquidAI/LFM3-1.7B` with LoRA on its attention, convolution
and feed-forward layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj`,
`out_proj`, `w1`, `w2`, `w3`; rank 16, alpha 32, dropout 0.05).

```python
from memorizz.finetune import FineTuning

ft = FineTuning(provider)
dataset = ft.create_dataset("manager", "memory_manager", name="Manager v3")
ft.generate(dataset.dataset_id, count=1700)
run = ft.start_run(dataset.dataset_id, detach=False)
print(run.metrics_before["ops_exact"], "→", run.metrics_after["ops_exact"])
```

### The dataset

Code writes each example from a **scenario**: a new fact, an event with a
time, two facts in one message, a changed fact, a correction, a request to
forget, a message that disagrees with memory, small talk, a hypothetical, a
fact about someone else, a passing state, and for consolidation a duplicate,
a conflict, old events, and mixes of them. The answer is right by
construction, so no model is needed. Test examples draw on names, places and
events the training examples never use.

Code-written messages read like templates. With `rewrite=True` a teacher
model rewords most of them the way a person would type them. A rewording is
kept only if every word the answer depends on is still in it. With
`verify=True` the teacher then answers a share of the reworded training
examples and all the reworded test examples from the student's own prompt,
and an example it answers differently is dropped.

Examples can also be added by hand, and from an agent's own calls (below).

### Training

The trainer writes the loss on the reply only, never on the prompt. Before
and after, it has the model answer the held-out examples and scores them:

| Measure | Counts |
|---|---|
| `ops_exact` | Replies with exactly the right operations on the right memories. The headline score |
| `content_f1` | How close the wording is to the right memory |
| `date_exact` | Events whose `when` resolves to the right date |
| `schema_valid` | Replies that follow the operation schema |
| `json_valid` | Replies that are JSON |

Each is reported overall, for turns and consolidation, and per scenario, so
you can see which kind of turn needs more examples.

A training step on LFM3 1.7B holds about 14 GB with every layer's
activations kept and about 7 GB with gradient checkpointing. On an Apple GPU
or a CPU the defaults are therefore batches of 2 with gradients added up
over 8 batches and checkpointing on; on an NVIDIA GPU, batches of 4 over 4
with it off. Both update on 16 examples at a time. On a 16 GB MacBook, 163
examples trained in five minutes and took `ops_exact` from 14% to 50% on 22
held-out examples; the 1,454-example set the shipped manager was trained on
takes about an hour.

### The gate

A new manager goes into use through a gate, because it writes to memory:

- With no manager in use, any version may be swapped in.
- Otherwise, on every held-out set both were scored on, the new one must be
  no more than 2 points of `ops_exact` worse on a fixed set, and at least
  as good on recent turns from your agents.
- If the two were never scored on the same set, the swap is refused until
  they are. `force=True` overrides, and so does *Swap in anyway* in the
  console.

```python
ft.manager_gate(run.run_id)            # {"status": "passed", "checks": [...]}
ft.swap("memory_manager", run.run_id)  # agents on "finetuned" follow
ft.swap_back("memory_manager")
```

## The learning loop

Every call a manager makes is kept in the memory provider: the turn, the
memories it was shown, its raw reply, and which operations were carried out
or skipped. That log is where the next version's training data comes from.

```python
from memorizz.memory_manager import ManagerLog

log = ManagerLog(provider)
for call in log.calls(agent.agent_id, limit=20):
    print(call["user"], [item["op"]["op"] for item in call["operations"]])

log.correct(call_id, [{"op": "NOOP"}], note="about her brother, not her")
log.confirm(other_call_id)   # it was right as it stood

ft.import_manager_calls(dataset.dataset_id)
```

A labelled call becomes an example. A quarter of them are held back as the
"recent turns" set the gate checks. The round then is: continue the version
in use on the new examples, replay a share of the earlier dataset so it
keeps what it knew, at half the learning rate, and swap in only if the gate
passes. The Fine-tuning page does each step: *From your agents* lists the
calls, *Train → Start from* continues a version, *Replay earlier data* mixes
the old set in.

## CLI

```bash
memorizz finetune create manager memory_manager --name "Manager v3"
memorizz finetune generate <dataset> --count 1700
memorizz finetune generate <dataset> --scenario retain_event --count 200 --rewrite
memorizz finetune train <dataset>
memorizz finetune manage "I did my first half marathon last Saturday" \
    --run <run> --today 2026-04-20
memorizz finetune calls --only skipped
memorizz finetune calls --import-into <dataset>
memorizz finetune gate <run>
memorizz finetune swap memory_manager <run>
memorizz finetune swap-back memory_manager
```

## What to keep in mind

- **The model decides, code checks.** The checks stop malformed and
  ungrounded operations. They cannot tell that "my brother moved to Leeds"
  is about someone else; that is what the model is trained for, and what the
  per-scenario scores measure.
- **The v2 model leans on a cue it no longer gets.** Scored on 72 held-out
  turns, it matched every answer when each example carried its own reply,
  and 90% with the neutral line: without the reply it misses messages that
  disagree with memory, and some passing states, and in a live agent it
  answered a request to forget with a change to the same value (which the
  checks skip). A model trained in MemoRizz never sees the cue, so
  retraining is the fix.
- **The manager is the one writer.** An agent whose turns a manager reads
  does not give its chat model `entity_memory_upsert` or `remember`; it
  keeps the tools that read memory. With its own write tools the chat model
  filed the user's facts under their name ("Leila") while the manager wrote
  to the user's record and was shown only that one, so it could not change
  or forget what the chat model had stored. The chat model is told that
  what the user shares, corrects or asks to forget is handled after the
  turn. Set `MemoryRoutingConfig(manager=False)` to keep the manager for
  consolidation only; the chat model then has its write tools again.
- **A local manager is one more model in memory.** With a local chat model
  and `d1`, a laptop holds three. It loads on first use and is shared by
  every agent in the process that names the same folder.
- **Prompts are not edited per dataset.** They ship with the model. A new
  prompt is a new model version.
- **The manager reviews the user's own record.** Facts about other entities
  stay with the background model in consolidation.
- **Sealed conversations are never read**, by the manager or anything else.
