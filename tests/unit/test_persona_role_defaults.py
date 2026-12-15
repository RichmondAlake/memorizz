"""How a persona's goals and background combine with its role's defaults."""

from __future__ import annotations

import pytest

from memorizz.long_term.semantic.persona import persona as persona_module
from memorizz.long_term.semantic.persona.persona import Persona
from memorizz.long_term.semantic.persona.role_type import PREDEFINED_INFO, RoleType

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _no_embeddings(monkeypatch):
    monkeypatch.setattr(Persona, "_generate_embedding", lambda self: [])
    yield persona_module


def test_a_role_of_your_own_keeps_your_words_without_general_filler():
    persona = Persona(
        name="Scout",
        role="Networking agent for a public profile",
        goals="Find people working on agent memory.",
        background="Built from a public LinkedIn profile.",
    )
    assert persona.role == "Networking agent for a public profile"
    assert persona.goals == "Find people working on agent memory."
    assert persona.background == "Built from a public LinkedIn profile."


def test_the_general_filler_still_fills_empty_fields():
    persona = Persona(name="Scout", role="Harbour pilot")
    general = PREDEFINED_INFO[RoleType.GENERAL]
    assert persona.goals == general["goals"]
    assert persona.background == general["background"]
    assert Persona(name="Zed", goals="Help ships.").goals == "Help ships."


def test_a_predefined_role_fills_only_the_fields_left_empty():
    persona = Persona(
        name="Ada", role=RoleType.CUSTOMER_SUPPORT, goals="Handle refunds."
    )
    own = PREDEFINED_INFO[RoleType.CUSTOMER_SUPPORT]
    # The author's goals stand as written; the role's stock text used to be
    # put in front of them.
    assert persona.goals == "Handle refunds."
    assert persona.background == own["background"]
