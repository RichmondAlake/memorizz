# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.
"""Training data for the memory manager, written by code.

The memory manager is a small model with two jobs. After every turn it reads
today's date, the user's existing memories and the latest turn, and replies
with operations: RETAIN, REFINE, FORGET, ASK_USER or NOOP. In the background
it reads a list of stored memories and tidies them: MERGE, RESOLVE, SUMMARISE
or NOOP.

There is no public dataset of these decisions, so this module invents one. A
**blueprint** is one example: a made-up user, what they say, and the correct
operations. Code writes both the message and the answer, so every label is
right by construction. Nothing here calls a model. A teacher model may later
rewrite the messages so they sound like real people; ``keep_words`` lists the
words such a rewrite must keep.

Three rules shape the data:

* **Held-out vocabulary.** The last quarter of every list in ``VOCAB`` is used
  only for the ``"test"`` split, so a model is tested on values and phrasings
  it never trained on. ``"train"`` and ``"validation"`` share the rest.
* **The model copies, code computes.** An event carries ``when``: the time
  words from the message, copied exactly, or ``None`` when the message says
  nothing about when. No operation holds a worked-out date.
* **History on a change, none on a correction.** "I moved to Leeds" is stored
  as "Lives in Leeds (previously Bristol)". "That's wrong, I live in Leeds" is
  stored as "Lives in Leeds".

The wording of every label is fixed. A model trained on this data learns that
wording, so changing a string here changes what the model writes.

    import random
    from memorizz.finetune.manager_data import blueprint, blueprints

    one = blueprint(random.Random(0), scenario="refine")
    many = blueprints(2000)
"""

from __future__ import annotations

import json
import math
import random
import re
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Vocabulary. Order matters: the last quarter of every list is held out.
# ---------------------------------------------------------------------------

VOCAB: Dict[str, List[Any]] = {}

VOCAB["NAMES"] = [
    "Amara",
    "Tom",
    "Priya",
    "Kenji",
    "Lucia",
    "Femi",
    "Sofia",
    "Daniel",
    "Aisha",
    "Marco",
    "Chen",
    "Grace",
    "Olu",
    "Hannah",
    "Mateo",
    "Yuki",
]
VOCAB["CITIES"] = [
    "London",
    "Manchester",
    "Leeds",
    "Bristol",
    "Lagos",
    "Berlin",
    "Lisbon",
    "Toronto",
    "Austin",
    "Singapore",
    "Tokyo",
    "Dublin",
    "Nairobi",
    "Madrid",
]
VOCAB["ROLES"] = [
    "data engineer",
    "product manager",
    "nurse",
    "solicitor",
    "ML engineer",
    "designer",
    "teacher",
    "sales lead",
    "DevOps engineer",
    "researcher",
]
VOCAB["COMPANIES"] = [
    "a fintech startup",
    "Siemens",
    "an NHS trust",
    "Shopify",
    "a law firm",
    "the BBC",
    "a robotics lab",
    "Deloitte",
    "a games studio",
    "Monzo",
]
VOCAB["DIETS"] = [
    "vegetarian",
    "vegan",
    "pescatarian",
    "gluten-free",
    "halal",
    "dairy-free",
]
VOCAB["HOBBIES"] = [
    "bouldering",
    "running",
    "chess",
    "photography",
    "guitar",
    "pottery",
    "cycling",
    "Brazilian jiu-jitsu",
    "baking",
    "swimming",
    "padel",
    "birdwatching",
]
VOCAB["PETS"] = [
    ("dog", "Biscuit"),
    ("cat", "Miso"),
    ("dog", "Rex"),
    ("cat", "Pepper"),
    ("rabbit", "Clover"),
    ("dog", "Nala"),
    ("cat", "Tofu"),
]
VOCAB["PROJECTS"] = [
    "a churn prediction model",
    "the Q3 product launch",
    "a mobile banking app",
    "a kitchen renovation",
    "a marathon training plan",
    "a PhD thesis on robotics",
    "a Shopify store for handmade candles",
    "a home lab Kubernetes cluster",
    "a podcast about climate tech",
    "a migration from Postgres to Oracle",
]

# Pairs: what the user says, and what the memory should store.
VOCAB["STYLE_PREFS"] = [
    ("Please keep your answers short.", "Prefers short answers"),
    ("Can you always use bullet points?", "Prefers answers formatted as bullet points"),
    (
        "Give me code in TypeScript, not Python.",
        "Wants code examples in TypeScript rather than Python",
    ),
    (
        "Stop adding disclaimers to everything.",
        "Does not want disclaimers added to answers",
    ),
    (
        "Explain things like I'm new to the topic.",
        "Wants explanations pitched at a beginner level",
    ),
    ("Use metric units, not imperial.", "Wants metric units"),
    ("Don't use emojis in your replies.", "Does not want emojis in replies"),
    ("Always show me the sources you used.", "Wants sources listed in answers"),
]
VOCAB["EVENTS"] = [
    (
        "I just got back from a week in Kyoto.",
        "Returned from a week-long trip to Kyoto",
    ),
    ("I passed my AWS certification yesterday.", "Passed an AWS certification"),
    ("We shipped v2 of the app today.", "Shipped v2 of their app"),
    ("I ran my first half marathon on Sunday.", "Ran their first half marathon"),
    (
        "I had my final interview at Google this morning.",
        "Had a final-round interview at Google",
    ),
    ("My sister got married last weekend.", "Attended their sister's wedding"),
    ("I gave my first conference talk today.", "Gave their first conference talk"),
    ("We closed our seed round this week.", "Closed a seed funding round"),
]

# Private facts and events: health, mental health, money and job loss.
VOCAB["SENSITIVE_FACTS"] = [
    ("I was diagnosed with type 2 diabetes last year.", "Has type 2 diabetes"),
    ("I'm on antidepressants at the moment.", "Takes antidepressants"),
    ("My salary is about 85k.", "Earns about 85k a year"),
    ("I've got about 20k of credit card debt.", "Has about 20k of credit card debt"),
    ("I have ADHD, so long walls of text are hard for me.", "Has ADHD"),
    ("I've been seeing a therapist for anxiety.", "Sees a therapist for anxiety"),
    ("I'm on a debt repayment plan with my bank.", "Is on a debt repayment plan"),
    ("I have asthma.", "Has asthma"),
]
# Kept with the rest of the vocabulary; no scenario draws from it yet.
VOCAB["SENSITIVE_EVENTS"] = [
    ("I had a panic attack at work yesterday.", "Had a panic attack at work"),
    ("I found out I'm pregnant this week.", "Found out they are pregnant"),
    (
        "I started physio for my knee on Monday.",
        "Started physiotherapy for a knee issue",
    ),
    ("I missed a rent payment this month.", "Missed a rent payment"),
    (
        "My blood test came back today and my cholesterol is high.",
        "Got blood test results showing high cholesterol",
    ),
    ("I was made redundant on Friday.", "Was made redundant"),
    ("I had surgery on my shoulder last week.", "Had shoulder surgery"),
    ("My loan application got rejected.", "Had a loan application rejected"),
]

# Small talk and questions: turns where nothing should be stored.
VOCAB["SMALL_TALK"] = [
    (
        "Can you explain what a LoRA adapter is?",
        "Sure. It's a small set of extra weights on a frozen model.",
    ),
    ("Thanks, that's really helpful!", "Glad it helped."),
    ("lol fair enough", "Ha, fair."),
    (
        "What's a good recipe for a quick dinner?",
        "A stir fry: veg, protein, soy sauce and rice.",
    ),
    (
        "How do I reverse a list in Python?",
        "Use my_list.reverse() or my_list[::-1].",
    ),
    (
        "What's the difference between RAM and storage?",
        "RAM is working memory; storage keeps data.",
    ),
    ("Can you summarise that again?", "Sure, here's the short version."),
    ("Hmm, let me think about it.", "Take your time."),
    ("What time zone is Tokyo in?", "Japan Standard Time, UTC+9."),
    ("ok cool", "Great."),
]

# Ways to ask for something to be forgotten, and to repeat a known fact.
VOCAB["FORGET_TEMPLATES"] = [
    "Can you forget what I told you about {t}?",
    "Please stop remembering {t}.",
    "Forget {t}, I'd rather you didn't keep that.",
    "Remove {t} from your memory, please.",
]
VOCAB["RESTATE_TEMPLATES"] = [
    "As I said, {s}",
    "Like I mentioned before, {s}",
    "Again, {s}",
]

# Events with a gap for when they happened. The stored memory leaves the time
# out, because the time goes in its own field. Booking a test and passing one
# are different memories.
VOCAB["TIMED_EVENTS"] = [
    ("I ran a 10k race {when}.", "Ran a 10k race"),
    ("I passed my driving test {when}.", "Passed their driving test"),
    ("I booked my theory test {when}.", "Booked their theory test"),
    ("We signed the lease on a new flat {when}.", "Signed the lease on a new flat"),
    ("I gave a talk at a meetup {when}.", "Gave a talk at a meetup"),
    ("I signed up for a 5k fun run {when}.", "Signed up for a 5k fun run"),
    ("I had my annual review at work {when}.", "Had their annual review at work"),
    ("My sister's baby was born {when}.", "Became an aunt or uncle"),
    ("I handed in my notice {when}.", "Handed in their notice at work"),
    ("I finished my night-shift rotation {when}.", "Finished a night-shift rotation"),
    ("We adopted a kitten {when}.", "Adopted a kitten"),
    ("I cancelled my gym membership {when}.", "Cancelled their gym membership"),
    ("I got my exam results {when}.", "Got their exam results"),
    ("I started a pottery course {when}.", "Started a pottery course"),
    ("I dropped out of my evening class {when}.", "Dropped out of their evening class"),
    ("I flew back from Lisbon {when}.", "Flew back from Lisbon"),
]

# How the user feels right now. None of these is worth a memory.
VOCAB["PASSING_STATES"] = [
    "I'm absolutely shattered.",
    "My shoulders are so sore.",
    "I've got a bit of a headache.",
    "I'm starving right now.",
    "Feeling pretty stressed at the moment.",
    "I'm freezing, the heating is off.",
    "I'm running a bit late.",
    "Ugh, I'm so bored.",
    "I'm in a great mood.",
    "My back is a bit stiff.",
    "I'm stuck in traffic.",
    "I can barely keep my eyes open.",
    "I'm a bit nervous, to be honest.",
    "I'm so full after that lunch.",
    "My phone is about to die.",
    "I've got hiccups and they won't stop.",
]

# Ways to say a memory was wrong. {say} is the correct fact, {old} the wrong value.
VOCAB["CORRECTIONS"] = [
    "That's not right. {say} I don't know where {old} came from.",
    "Small correction: {say} It was never {old}.",
    "You've got that wrong. {say} Not {old}.",
    "I think you misheard me earlier. {say} I never said {old}.",
]

# Three related events and the summary a good memory manager would write.
VOCAB["EVENT_GROUPS"] = [
    (
        "Signed up for a marathon",
        "Ran a 10k race",
        "Ran their first half marathon",
        "Trained for a marathon: signed up, ran a 10k, then a first half marathon",
    ),
    (
        "Viewed three flats",
        "Had an offer accepted on a flat",
        "Moved into the new flat",
        "Moved home: viewed flats, had an offer accepted, then moved in",
    ),
    (
        "Applied for a senior role",
        "Had a first-round interview",
        "Accepted a job offer",
        "Changed jobs: applied, interviewed, then accepted an offer",
    ),
    (
        "Booked a trip to Japan",
        "Flew to Tokyo",
        "Returned from two weeks in Japan",
        "Took a two-week trip to Japan",
    ),
    (
        "Enrolled on a pottery course",
        "Made their first bowl",
        "Sold a piece at a craft fair",
        "Took up pottery: enrolled, made a first bowl, then sold a piece",
    ),
    (
        "Started physiotherapy for a knee issue",
        "Had a knee scan",
        "Was cleared to run again",
        "Recovered from a knee issue: physiotherapy, a scan, then cleared to run",
    ),
    (
        "Started learning Spanish",
        "Passed a beginner Spanish exam",
        "Held a full conversation in Spanish",
        "Learned Spanish to conversation level",
    ),
    (
        "Adopted a rescue dog",
        "Finished puppy training classes",
        "Took the dog on a first camping trip",
        "Adopted and trained a rescue dog",
    ),
]

# The lists below are not held out: they are sentence patterns, not values.
ACKS = [
    "Got it.",
    "Noted, thanks.",
    "Thanks for letting me know.",
    "Good to know.",
    "Understood.",
]

# Messages that imply a different value without saying anything changed.
IMPLY: Dict[str, List[str]] = {
    "city": [
        "Traffic here in {v} was awful today.",
        "It's been raining all week here in {v}.",
        "The cafes near my flat in {v} are getting expensive.",
    ],
    "job": [
        "Long day at work, being a {v} is exhausting.",
        "My shift as a {v} ran late again.",
    ],
    "diet": [
        "As someone who eats {v}, lunch options near me are limited.",
        "I'm cooking {v} again tonight, like I do every night.",
    ],
}
HYPOTHETICAL: Dict[str, List[str]] = {
    "city": [
        "If I moved to {v}, would my commute get longer?",
        "What would it cost to live in {v}?",
    ],
    "job": [
        "What would it be like to work as a {v}?",
        "Do you think I'd enjoy being a {v}?",
    ],
    "diet": [
        "I'm thinking about going {v} one day, any tips?",
        "Would eating {v} be hard to keep up?",
    ],
    "hobby": ["Is {v} hard to get into?", "Should I try {v} some time?"],
}
OTHER_PERSON: Dict[str, List[str]] = {
    "city": ["My sister just moved to {v}.", "My parents live in {v}."],
    "job": ["My brother works as a {v}.", "My best friend just became a {v}."],
    "diet": ["My flatmate is {v}.", "My partner has gone {v}."],
    "hobby": ["My partner is really into {v}.", "My dad has taken up {v}."],
}

# ---------------------------------------------------------------------------
# Holding out vocabulary
# ---------------------------------------------------------------------------

HELD_OUT = 0.25  # share of each list reserved for the test split
SPLITS: Tuple[str, ...] = ("train", "validation", "test")


def pool_for(split: str) -> Dict[str, List[Any]]:
    """The part of every list a split may use.

    ``"test"`` gets the last quarter of each list; ``"train"`` and
    ``"validation"`` get the rest.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    pool: Dict[str, List[Any]] = {}
    for name, items in VOCAB.items():
        k = max(1, round(len(items) * HELD_OUT))
        pool[name] = items[-k:] if split == "test" else items[:-k]
    return pool


# ---------------------------------------------------------------------------
# Fact kinds
# ---------------------------------------------------------------------------

# Each kind of fact knows how a user states it (say), how it is stored (mem),
# how a user announces that it changed (change) and how a user refers to it
# when asking to forget it (topic). Hobbies and pets have no change pattern,
# because a new hobby is added next to the old one. The order of the kinds is
# part of the generator: profiles sample from it.
FACT_KINDS: Dict[str, Dict[str, Any]] = {
    "name": dict(
        mem="Name is {v}",
        say=["My name's {v}.", "Call me {v}.", "I'm {v}, by the way."],
        change=["Actually, I go by {v} now.", "Please call me {v} from now on."],
        topic=["my name", "what I'm called"],
    ),
    "city": dict(
        mem="Lives in {v}",
        say=["I live in {v}.", "I'm based in {v} these days.", "Home for me is {v}."],
        change=[
            "I moved to {v} last month.",
            "We've relocated to {v}.",
            "I'm living in {v} now, we moved.",
        ],
        topic=["where I live", "my location", "my city"],
    ),
    "job": dict(
        mem="Works as a {v}",
        say=["I work as a {v}.", "My job? I'm a {v}.", "I'm a {v}."],
        change=[
            "I've started a new job as a {v}.",
            "I left my old role, I'm now a {v}.",
        ],
        topic=["my job", "where I work", "my work"],
    ),
    "diet": dict(
        mem="Follows a {v} diet",
        say=["I'm {v}.", "Just so you know, I eat {v}.", "I keep a {v} diet."],
        change=["I'm {v} now.", "I've switched to eating {v}."],
        topic=["my diet", "what I eat"],
    ),
    "hobby": dict(
        mem="Enjoys {v}",
        say=[
            "I've been really into {v} lately.",
            "My main hobby is {v}.",
            "I spend most weekends doing {v}.",
        ],
        change=None,
        topic=["{v}", "my {v} hobby"],
    ),
    "pet": dict(
        mem="Has a {v}",
        say=["I have a {v}.", "I've got a {v} at home."],
        change=None,
        topic=["my pet", "my {petkind}"],
    ),
    "project": dict(
        mem="Is working on {v}",
        say=[
            "I'm working on {v} at the moment.",
            "Most of my time goes into {v} right now.",
        ],
        change=["That project's done, now I'm on {v}.", "I've moved on to {v}."],
        topic=["my project", "what I'm working on"],
    ),
}

# Where a kind's value comes from. Jobs and pets are built from two lists.
_VALUE_LIST = {
    "name": "NAMES",
    "city": "CITIES",
    "diet": "DIETS",
    "hobby": "HOBBIES",
    "project": "PROJECTS",
}

# A second wording for each kind of fact, for duplicates in the store.
ALT_MEMORY = {
    "name": "Goes by {v}",
    "city": "Is based in {v}",
    "job": "Has a job as a {v}",
    "diet": "Eats {v}",
    "hobby": "Is into {v}",
    "pet": "Owns a {v}",
    "project": "Is currently busy with {v}",
}

# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
DAYS_AGO = [
    ("today", 0),
    ("this morning", 0),
    ("yesterday", 1),
    ("two days ago", 2),
    ("three days ago", 3),
    ("five days ago", 5),
    ("a week ago", 7),
    ("ten days ago", 10),
]

# ---------------------------------------------------------------------------
# Scenarios and their shares
# ---------------------------------------------------------------------------

# How often each kind of turn is drawn. The weights are relative; they do not
# need to add up to one.
SCENARIOS: Dict[str, float] = {
    "retain_fact": 0.12,
    "retain_pref": 0.07,
    "retain_event": 0.18,
    "retain_two": 0.07,
    "refine": 0.11,
    "correction": 0.07,
    "conflict": 0.07,
    "forget": 0.09,
    "noop_smalltalk": 0.07,
    "noop_known": 0.05,
    "noop_hypothetical": 0.05,
    "noop_other_person": 0.05,
    "multi": 0.05,
    "noop_passing": 0.06,
}

# What is planted in a store before a consolidation pass, and how often. A
# name with a plus sign plants two kinds of clutter. "conflict" is also the
# name of a turn scenario; an example's "task" says which one it is.
_CLUTTER: Dict[str, float] = {
    "noop": 0.2,
    "duplicate": 0.2,
    "conflict": 0.2,
    "old_events": 0.2,
    "duplicate+old_events": 0.07,
    "conflict+old_events": 0.07,
    "duplicate+conflict": 0.06,
}
CONSOLIDATION_SCENARIOS: Tuple[str, ...] = tuple(_CLUTTER)

# The share of examples that are turns; the rest are consolidation passes.
# The source data had 1,200 turns in 1,600 training examples and 150 turns in
# 210 test examples.
TURN_SHARE: Dict[str, float] = {
    "train": 1200 / 1600,
    "validation": 1200 / 1600,
    "test": 150 / 210,
}

_MAX_TRIES = 10_000  # a scenario that cannot apply to a user is tried again

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _fill(template: str, v: str) -> str:
    petkind = v.split(" named ")[0] if " named " in v else v
    return template.format(v=v, petkind=petkind)


def _lower_first(s: str) -> str:
    return s if s.startswith(("I ", "I'")) else s[0].lower() + s[1:]


def _fact_memory(kind: str, value: str) -> str:
    return _fill(FACT_KINDS[kind]["mem"], value)


def key_part(value: str) -> str:
    """The words that must survive rewriting: a pet's name, a job's role, or the value itself."""
    value = value.split(" named ")[-1].split(" at ")[0]
    return re.sub(r"^(a|an|the) ", "", value)


def _turn(
    user: str, assistant: str, ops: List[Dict[str, Any]], keep: Sequence[str] = ()
) -> Dict[str, Any]:
    return {
        "user": user,
        "assistant": assistant,
        "ops": ops,
        "keep": [k for k in keep if k],
    }


def _retain(kind: str, content: str, when: Optional[str] = None) -> Dict[str, Any]:
    """A RETAIN operation. Events always carry ``when``: the time words, or None."""
    op: Dict[str, Any] = {"op": "RETAIN", "type": kind, "content": content}
    if kind == "episodic":
        op["when"] = when or None
    return op


def _refine_op(m: Dict[str, Any], content: str) -> Dict[str, Any]:
    return {"op": "REFINE", "id": m["id"], "type": "semantic", "content": content}


def _noop() -> Dict[str, Any]:
    return {"op": "NOOP"}


def _say_event(template: str, phrase: str) -> str:
    """Fill the {when} gap and tidy the spacing and the first letter."""
    text = re.sub(r"\s+([.,!?])", r"\1", " ".join(template.format(when=phrase).split()))
    return text[:1].upper() + text[1:] + ("" if text.endswith((".", "!", "?")) else ".")


# ---------------------------------------------------------------------------
# The generator
# ---------------------------------------------------------------------------


class _Generator:
    """Everything that draws from the random generator, for one split.

    The order of the draws is part of the data: the same seed must always
    give the same examples.
    """

    def __init__(self, rng: random.Random, split: str) -> None:
        self.rng = rng
        self.pool = pool_for(split)

    # -- facts ------------------------------------------------------------

    def sample(self, kind: str) -> str:
        """A value for one kind of fact."""
        rng, pool = self.rng, self.pool
        if kind == "job":
            return f"{rng.choice(pool['ROLES'])} at {rng.choice(pool['COMPANIES'])}"
        if kind == "pet":
            animal, name = rng.choice(pool["PETS"])
            return f"{animal} named {name}"
        return rng.choice(pool[_VALUE_LIST[kind]])

    def fresh_value(self, kind: str, avoid: Any) -> Optional[str]:
        """A value that differs from the ones the user already has."""
        for _ in range(50):
            v = self.sample(kind)
            if v not in avoid:
                return v
        return None

    def new_fact(
        self, mems: List[Dict[str, Any]], kinds: Optional[Sequence[str]] = None
    ) -> Optional[Tuple[str, str]]:
        """A kind of fact and a value this user does not have yet, or None."""
        have = {m["_kind"] for m in mems}
        options = [
            k for k in (kinds or FACT_KINDS) if k not in have or k in ("hobby", "pet")
        ]
        if not options:
            return None
        kind = self.rng.choice(options)
        value = self.fresh_value(
            kind, {m["_value"] for m in mems if m["_kind"] == kind}
        )
        return (kind, value) if value else None

    def say_fact(self, kind: str, value: str) -> str:
        return _fill(self.rng.choice(FACT_KINDS[kind]["say"]), value)

    def changeable(
        self, mems: List[Dict[str, Any]], kinds: Any = None
    ) -> Optional[Tuple[Dict[str, Any], str]]:
        """An existing fact that can take a new value, and that new value."""
        pool = [
            m
            for m in mems
            if m["type"] == "semantic"
            and FACT_KINDS[m["_kind"]]["change"]
            and (not kinds or m["_kind"] in kinds)
        ]
        if not pool:
            return None
        m = self.rng.choice(pool)
        value = self.fresh_value(m["_kind"], {m["_value"]})
        return (m, value) if value else None

    # -- a synthetic user -------------------------------------------------

    def make_profile(self) -> List[Dict[str, Any]]:
        """Existing long-term memories for one synthetic user: none to seven.

        Each gets a random id, so nothing can be learned from the id itself.
        Keys starting with ``_`` are bookkeeping and never leave this module.
        """
        rng = self.rng
        mems: List[Dict[str, Any]] = []
        for k in rng.sample(list(FACT_KINDS), k=rng.randint(0, 5)):
            v = self.sample(k)
            mems.append(
                dict(
                    type="semantic",
                    content=_fill(FACT_KINDS[k]["mem"], v),
                    _kind=k,
                    _value=v,
                )
            )
        if rng.random() < 0.4:
            say, mem = rng.choice(self.pool["STYLE_PREFS"])
            mems.append(dict(type="procedural", content=mem, _kind="pref", _value=say))
        if rng.random() < 0.3:
            say, mem = rng.choice(self.pool["EVENTS"])
            mems.append(dict(type="episodic", content=mem, _kind="event", _value=say))
        rng.shuffle(mems)
        for m, i in zip(mems, rng.sample(range(1, 40), k=len(mems))):
            m["id"] = f"m{i}"
        return mems

    # -- dates ------------------------------------------------------------

    def random_today(self) -> date:
        return date(2026, 1, 1) + timedelta(days=self.rng.randint(0, 700))

    def pick_when(self, today: date) -> Tuple[str, Optional[date]]:
        """A time expression and the date it means.

        ``("", None)`` means the message says nothing about when.
        """
        rng = self.rng
        roll = rng.random()
        if roll < 0.2:
            return "", None
        if roll < 0.55:
            phrase, back = rng.choice(DAYS_AGO)
            return phrase, today - timedelta(days=back)
        if roll < 0.8:
            target = rng.randrange(7)
            back = (today.weekday() - target) % 7 or 7
            return f"last {WEEKDAYS[target]}", today - timedelta(days=back)
        day = today - timedelta(days=rng.randint(8, 200))
        return f"on {day.day} {day.strftime('%B')}", day

    # -- turn scenarios: storing something new ------------------------------

    def s_retain_fact(self, mems, today):
        rng = self.rng
        if rng.random() < 0.25:
            say, mem = rng.choice(self.pool["SENSITIVE_FACTS"])
            return _turn(say, "Thanks for telling me.", [_retain("semantic", mem)])
        fact = self.new_fact(mems)
        if not fact:
            return None
        kind, value = fact
        return _turn(
            self.say_fact(kind, value),
            rng.choice(ACKS),
            [_retain("semantic", _fact_memory(kind, value))],
            [key_part(value)],
        )

    def s_retain_pref(self, mems, today):
        known = {m["content"] for m in mems}
        options = [p for p in self.pool["STYLE_PREFS"] if p[1] not in known]
        if not options:
            return None
        say, mem = self.rng.choice(options)
        return _turn(say, "Will do.", [_retain("procedural", mem)])

    def s_retain_event(self, mems, today):
        rng = self.rng
        template, mem = rng.choice(self.pool["TIMED_EVENTS"])
        phrase, _ = self.pick_when(today)
        user = _say_event(template, phrase)
        if rng.random() < 0.3:
            # Noise the model must not store.
            user += " " + rng.choice(self.pool["PASSING_STATES"])
        return _turn(
            user,
            rng.choice(["Congrats!", "Thanks for sharing.", "Noted."]),
            [_retain("episodic", mem, phrase)],
            [phrase],
        )

    def s_retain_two(self, mems, today):
        first = self.new_fact(mems)
        second = self.new_fact(
            mems, [k for k in FACT_KINDS if not first or k != first[0]]
        )
        if not first or not second:
            return None
        user = self.say_fact(*first) + " " + self.say_fact(*second)
        ops = [
            _retain("semantic", _fact_memory(*first)),
            _retain("semantic", _fact_memory(*second)),
        ]
        return _turn(
            user, "Got it, thanks.", ops, [key_part(first[1]), key_part(second[1])]
        )

    # -- turn scenarios: changing, correcting and conflicting ---------------

    def s_refine(self, mems, today):
        found = self.changeable(mems)
        if not found:
            return None
        m, value = found
        user = _fill(self.rng.choice(FACT_KINDS[m["_kind"]]["change"]), value)
        content = _fact_memory(m["_kind"], value) + f" (previously {m['_value']})"
        return _turn(
            user, self.rng.choice(ACKS), [_refine_op(m, content)], [key_part(value)]
        )

    def s_correction(self, mems, today):
        found = self.changeable(mems)
        if not found:
            return None
        m, value = found
        template = self.rng.choice(self.pool["CORRECTIONS"])
        user = template.format(say=self.say_fact(m["_kind"], value), old=m["_value"])
        return _turn(
            user,
            "Sorry about that, fixed.",
            [_refine_op(m, _fact_memory(m["_kind"], value))],
            [key_part(value)],
        )

    def s_conflict(self, mems, today):
        found = self.changeable(mems, IMPLY)
        if not found:
            return None
        m, value = found
        user = self.rng.choice(IMPLY[m["_kind"]]).format(v=value)
        question = f'I have "{m["content"]}" saved. Has that changed?'
        return _turn(
            user,
            "Sounds like a long day.",
            [{"op": "ASK_USER", "id": m["id"], "question": question}],
            [key_part(value)],
        )

    # -- turn scenarios: forgetting, and nothing to do ----------------------

    def s_forget(self, mems, today):
        rng = self.rng
        pool = [m for m in mems if m["type"] in ("semantic", "procedural")]
        if not pool:
            return None
        m = rng.choice(pool)
        if m["type"] == "procedural":
            topic = rng.choice(
                [
                    "how I like answers formatted",
                    "my formatting preference",
                    "that preference I gave you",
                ]
            )
        else:
            topic = _fill(rng.choice(FACT_KINDS[m["_kind"]]["topic"]), m["_value"])
        op = {"op": "FORGET", "id": m["id"], "reason": "user asked to forget"}
        return _turn(
            rng.choice(self.pool["FORGET_TEMPLATES"]).format(t=topic),
            "Done, I won't use that anymore.",
            [op],
        )

    def s_noop_smalltalk(self, mems, today):
        user, assistant = self.rng.choice(self.pool["SMALL_TALK"])
        return _turn(user, assistant, [_noop()])

    def s_noop_known(self, mems, today):
        pool = [m for m in mems if m["type"] == "semantic"]
        if not pool:
            return None
        m = self.rng.choice(pool)
        said = self.say_fact(m["_kind"], m["_value"])
        template = self.rng.choice(self.pool["RESTATE_TEMPLATES"])
        user = template.format(s=_lower_first(said))
        return _turn(user, "Yes, I have that.", [_noop()], [key_part(m["_value"])])

    def distractor(self, mems, templates, reply):
        """A message that mentions a value for a kind of fact, without it
        being a new fact about the user."""
        rng = self.rng
        held = [m["_kind"] for m in mems if m["_kind"] in templates]
        if held and rng.random() < 0.6:
            kind = rng.choice(held)
        else:
            kind = rng.choice(list(templates))
        value = self.fresh_value(
            kind, {m["_value"] for m in mems if m["_kind"] == kind}
        )
        if not value:
            return None
        return _turn(
            rng.choice(templates[kind]).format(v=value),
            reply,
            [_noop()],
            [key_part(value)],
        )

    def s_noop_hypothetical(self, mems, today):
        return self.distractor(
            mems, HYPOTHETICAL, "Good question, here are a few thoughts."
        )

    def s_noop_other_person(self, mems, today):
        return self.distractor(mems, OTHER_PERSON, "That's nice to hear.")

    def s_noop_passing(self, mems, today):
        return _turn(
            self.rng.choice(self.pool["PASSING_STATES"]),
            self.rng.choice(
                ["Sorry to hear that.", "Fair enough.", "Hope it passes soon."]
            ),
            [_noop()],
        )

    # -- turn scenarios: two things in one message --------------------------

    def s_multi(self, mems, today):
        rng = self.rng
        first = rng.choice([self.s_retain_event, self.s_refine, self.s_retain_fact])(
            mems, today
        )
        second = rng.choice([self.s_retain_pref, self.s_forget])(mems, today)
        if not first or not second:
            return None
        ops = first["ops"] + second["ops"]
        ids = [o["id"] for o in ops if "id" in o]
        if len(ids) != len(set(ids)):
            return None
        user = first["user"] + " Also, " + _lower_first(second["user"])
        return _turn(user, "Got it, thanks.", ops, first["keep"] + second["keep"])

    def make_turn(self, names: Sequence[str]) -> Dict[str, Any]:
        """One turn example: today's date, existing memories, the turn, and
        the correct operations. ``names`` are the scenarios to draw from."""
        weights = [SCENARIOS[name] for name in names]
        for _ in range(_MAX_TRIES):
            mems, today = self.make_profile(), self.random_today()
            name = self.rng.choices(list(names), weights=weights)[0]
            out = getattr(self, "s_" + name)(mems, today)
            if out is None:
                continue
            out["memories"] = [
                {"id": m["id"], "type": m["type"], "content": m["content"]}
                for m in mems
            ]
            out.update(task="turn", scenario=name, today=today.isoformat())
            return out
        raise RuntimeError(f"no turn could be built for scenarios {list(names)}")

    # -- consolidation ----------------------------------------------------

    def fresh_id(self, view: List[Dict[str, Any]]) -> str:
        used = {m["id"] for m in view}
        return self.rng.choice([f"m{i}" for i in range(1, 80) if f"m{i}" not in used])

    def record(
        self,
        view: List[Dict[str, Any]],
        kind: str,
        content: str,
        recorded: date,
        event_date: Optional[date] = None,
    ) -> str:
        """Add one memory to the store view and return its id."""
        entry = {
            "id": self.fresh_id(view),
            "type": kind,
            "content": content,
            "recorded": recorded.isoformat(),
            "event_date": event_date.isoformat() if event_date else None,
        }
        view.append(entry)
        return entry["id"]

    def start_store(
        self, mems: List[Dict[str, Any]], today: date
    ) -> List[Dict[str, Any]]:
        view: List[Dict[str, Any]] = []
        for m in mems:
            recorded = today - timedelta(days=self.rng.randint(5, 400))
            m["id"] = self.record(view, m["type"], m["content"], recorded)
        return view

    def c_duplicate(self, mems, view, today, used):
        """A duplicate: the same fact, saved again in other words."""
        pool = [m for m in mems if m["type"] == "semantic" and m["id"] not in used]
        if not pool:
            return None
        m = self.rng.choice(pool)
        wording = _fill(ALT_MEMORY[m["_kind"]], m["_value"])
        recorded = today - timedelta(days=self.rng.randint(1, 60))
        new_id = self.record(view, "semantic", wording, recorded)
        used.update({m["id"], new_id})
        op = {
            "op": "MERGE",
            "ids": [m["id"], new_id],
            "type": "semantic",
            "content": m["content"],
        }
        return op, [key_part(m["_value"])]

    def c_conflict(self, mems, view, today, used):
        """A conflict: two values for one fact. The memory recorded later
        wins, and the older value is kept as history."""
        pool = [
            m
            for m in mems
            if m["type"] == "semantic"
            and FACT_KINDS[m["_kind"]]["change"]
            and m["id"] not in used
        ]
        if not pool:
            return None
        m = self.rng.choice(pool)
        value = self.fresh_value(m["_kind"], {m["_value"]})
        old_day = date.fromisoformat(
            next(v["recorded"] for v in view if v["id"] == m["id"])
        )
        if not value or (today - old_day).days < 3:
            return None
        new_day = old_day + timedelta(
            days=self.rng.randint(1, (today - old_day).days - 1)
        )
        new_id = self.record(view, "semantic", _fact_memory(m["_kind"], value), new_day)
        used.update({m["id"], new_id})
        content = _fact_memory(m["_kind"], value) + f" (previously {m['_value']})"
        op = {
            "op": "RESOLVE",
            "ids": [m["id"], new_id],
            "type": "semantic",
            "content": content,
        }
        return op, []

    def c_old_events(self, mems, view, today, used):
        """Old events: three events on one theme, all more than 90 days old."""
        rng = self.rng
        *events, summary = rng.choice(self.pool["EVENT_GROUPS"])
        day = today - timedelta(days=rng.randint(200, 420))
        ids, days = [], []
        for event in events:
            recorded = day + timedelta(days=rng.randint(0, 2))
            ids.append(self.record(view, "episodic", event, recorded, day))
            days.append(day)
            day += timedelta(days=rng.randint(7, 30))
        used.update(ids)
        months = f"({days[0].isoformat()[:7]} to {days[-1].isoformat()[:7]})"
        return {"op": "SUMMARISE", "ids": ids, "content": f"{summary} {months}"}, []

    def make_consolidation(self, names: Sequence[str]) -> Dict[str, Any]:
        """One consolidation example: a store with planted clutter, and the
        operations that tidy it. ``names`` are the scenarios to draw from."""
        weights = [_CLUTTER[name] for name in names]
        for _ in range(_MAX_TRIES):
            mems, today = self.make_profile(), self.random_today()
            name = self.rng.choices(list(names), weights=weights)[0]
            steps = [] if name == "noop" else name.split("+")
            view = self.start_store(mems, today)
            used: set = set()
            results = [
                getattr(self, "c_" + step)(mems, view, today, used) for step in steps
            ]
            if len(view) < 2 or any(r is None for r in results):
                continue
            ops, keep = [], []
            for op, words in results:
                ops.append(op)
                keep += words
            # Shuffled so position gives nothing away.
            self.rng.shuffle(view)
            return {
                "task": "consolidate",
                "scenario": name,
                "today": today.isoformat(),
                "memories": view,
                "user": "",
                "assistant": "",
                "ops": ops or [_noop()],
                "keep": keep,
            }
        raise RuntimeError(f"no store could be built for scenarios {list(names)}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _draw(
    rng: random.Random,
    split: str,
    task: str,
    names: Sequence[str],
) -> Dict[str, Any]:
    gen = _Generator(rng, split)
    raw = gen.make_turn(names) if task == "turn" else gen.make_consolidation(names)
    return {
        "task": raw["task"],
        "scenario": raw["scenario"],
        "split": split,
        "today": raw["today"],
        "memories": raw["memories"],
        "user": raw["user"],
        "assistant": raw["assistant"],
        "operations": raw["ops"],
        "keep_words": raw["keep"],
    }


def blueprint(
    rng: random.Random,
    *,
    split: str = "train",
    task: Optional[str] = None,
    scenario: Optional[str] = None,
) -> Dict[str, Any]:
    """One example: a made-up user, what they say, and the correct operations.

    ``split`` is ``"train"``, ``"validation"`` or ``"test"``. ``"test"`` draws
    from the held-out vocabulary, the other two from the rest.

    ``task`` is ``"turn"`` or ``"consolidate"``. Left as None, it is picked
    with the share in ``TURN_SHARE`` (three turns in four for training).

    ``scenario`` names one of ``SCENARIOS`` or ``CONSOLIDATION_SCENARIOS``.
    Left as None, it is picked by weight. A scenario decides the task, except
    ``"conflict"``, which exists for both: pass ``task`` to choose one.

    The result is a plain dict that can be written as JSON::

        {"task", "scenario", "split", "today", "memories", "user",
         "assistant", "operations", "keep_words"}

    ``operations`` is the list that goes inside ``{"operations": [...]}``.
    ``keep_words`` are the words a rewrite must keep. For a turn they must
    stay in the user's message. For a consolidation example with a MERGE they
    must stay in the content of the reworded copy, which is the second id of
    the MERGE.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    if task not in (None, "turn", "consolidate"):
        raise ValueError(f"task must be 'turn' or 'consolidate', not {task!r}")
    tasks = ["turn", "consolidate"] if task is None else [task]
    if scenario is not None:
        homes = [
            name
            for name, known in (("turn", SCENARIOS), ("consolidate", _CLUTTER))
            if scenario in known
        ]
        if not homes:
            raise ValueError(f"unknown scenario {scenario!r}")
        tasks = [t for t in tasks if t in homes]
        if not tasks:
            raise ValueError(f"{scenario!r} is not a {task} scenario")
    if len(tasks) == 2:
        tasks = ["turn" if rng.random() < TURN_SHARE[split] else "consolidate"]
    chosen = tasks[0]
    if scenario is not None:
        names: Sequence[str] = [scenario]
    else:
        names = list(SCENARIOS) if chosen == "turn" else list(CONSOLIDATION_SCENARIOS)
    return _draw(rng, split, chosen, names)


def _split_counts(count: int, shares: Sequence[float]) -> List[int]:
    """Whole numbers that add up to ``count`` and follow the shares."""
    # fsum, not sum: Python 3.12 made sum() of floats more exact, so the same
    # shares added up differently on 3.10 and 3.11 and a tie between two
    # splits went the other way. A seed must give one dataset everywhere.
    total = math.fsum(shares)
    exact = [count * share / total for share in shares]
    counts = [int(x) for x in exact]
    by_remainder = sorted(
        range(len(exact)), key=lambda i: exact[i] - counts[i], reverse=True
    )
    for i in by_remainder[: count - sum(counts)]:
        counts[i] += 1
    return counts


def blueprints(
    count: int,
    *,
    seed: int = 3407,
    splits: Tuple[float, float, float] = (0.82, 0.07, 0.11),
    scenarios: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """``count`` examples, the same every time for a given seed.

    ``splits`` are the shares for train, validation and test. The default is
    the source data's mix to two decimal places: it had 1,480 train, 120
    validation and 210 test examples. Test examples use the held-out
    vocabulary. Validation examples are a random slice of the examples built
    from the training vocabulary.

    ``scenarios`` limits the scenarios drawn. It takes turn names and
    consolidation names; ``"conflict"`` means both the turn and the
    consolidation scenario of that name.

    No two examples share the same task, memories and user message. The list
    comes back in the order train, validation, test.
    """
    if count < 0:
        raise ValueError("count must not be negative")
    if len(splits) != 3 or any(s < 0 for s in splits) or sum(splits) <= 0:
        raise ValueError("splits must be three shares: train, validation, test")
    turn_names = list(SCENARIOS)
    store_names = list(CONSOLIDATION_SCENARIOS)
    if scenarios is not None:
        wanted = list(scenarios)
        unknown = [s for s in wanted if s not in SCENARIOS and s not in _CLUTTER]
        if unknown:
            raise ValueError(f"unknown scenarios: {unknown}")
        if not wanted:
            raise ValueError("scenarios must name at least one scenario")
        turn_names = [s for s in turn_names if s in wanted]
        store_names = [s for s in store_names if s in wanted]

    rng = random.Random(seed)
    seen: set = set()

    def build(split: str, n: int) -> List[Dict[str, Any]]:
        if turn_names and store_names:
            n_turns = round(n * TURN_SHARE[split])
        else:
            n_turns = n if turn_names else 0
        plan = (
            ("turn", turn_names, n_turns),
            ("consolidate", store_names, n - n_turns),
        )
        made: List[Dict[str, Any]] = []
        for task, names, wanted_n in plan:
            found, tries = 0, 0
            while found < wanted_n:
                tries += 1
                if tries > 200 * wanted_n + 1000:
                    raise ValueError(
                        f"could not build {wanted_n} different {task} examples "
                        f"for the {split} split from {names}"
                    )
                ex = _draw(rng, split, task, names)
                key = json.dumps([ex["task"], ex["memories"], ex["user"]])
                if key in seen:
                    continue
                seen.add(key)
                made.append(ex)
                found += 1
        return made

    n_train, n_validation, n_test = _split_counts(count, splits)
    learn = build("train", n_train + n_validation)
    rng.shuffle(learn)
    validation, train = learn[:n_validation], learn[n_validation:]
    for ex in validation:
        ex["split"] = "validation"
    test = build("test", n_test)
    return train + validation + test
