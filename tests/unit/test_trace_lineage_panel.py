"""The Memory lineage panel: one row per turn, a column per evidence stage."""

import re

from memorizz.ui.state import templates

NOTE = (
    "No artifact binding recorded. Aggregate memory counts do not establish "
    "which source produced an artifact."
)


def _ref(name, role="retrieved_supporting_evidence"):
    return {"ref": name, "resource_type": "memory", "version": None, "role": role}


def _row(turn, **fields):
    row = {
        "turn_id": turn,
        "root_trace_id": f"root-{turn}",
        "task_id": None,
        "expected": [],
        "retrieved": [],
        "supplied": [],
        "output_bound": [],
        "state": "not_observable",
    }
    row.update(fields)
    return row


def _render(rows, ledger=()):
    inspectors = {
        "memory": rows,
        "artifacts": [],
        "contracts": [],
        "selection_ledger": list(ledger),
    }
    page = templates.get_template("trace_inspectors.html").render(
        trace_inspectors=inspectors, trace_capabilities={}, trace_permissions={}
    )
    start = page.index('id="trace-lineage-inspectors"')
    return page[start : page.index('id="trace-artifact-provenance"')]


def _text(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def test_a_turn_is_one_row_and_the_stage_names_are_said_once():
    rows = [
        _row("turn-empty"),
        _row(
            "turn-counted",
            capture_note=NOTE,
            observed_supplied_count=33,
            legacy_source_ids=[],
        ),
        _row(
            "turn-matched",
            task_id="slides",
            state="exact_match",
            expected=[_ref("doc-1", "authoritative_current_source")],
            supplied=[_ref("doc-1")],
            output_bound=[_ref("doc-1")],
        ),
    ]
    html = _render(rows)
    text = _text(html)

    # The column header names each stage; rows do not repeat it as a heading
    # (an open row's list keeps one for screen readers and phones).
    assert html.count('role="columnheader"') == 6
    assert "Expected / authoritative" in text
    # Nothing recorded and nothing to open: a plain row, not a disclosure.
    assert html.count('class="lin-row lin-row--flat"') == 1
    assert html.count('<details class="lin-row"') == 2
    # The reason is said once, above the rows, however many turns lack it.
    assert text.count(NOTE) == 1
    assert "Observed supplied items: 33" in text
    assert "33 items" in text and "no references" in text
    # States read as words; a matched turn is not styled as a warning.
    assert 'data-tone="ok">Matched' in html
    assert html.count('data-tone="none">Not recorded') == 2
    assert "Task slides" in text
    # The strip counts what the rows hold.
    assert "Turns 3" in text and "Lineage matched 1 of 3" in text
    assert "Memory supplied 34 items" in text and "Not recorded 2 turns" in text


def test_a_turn_with_some_references_says_how_many_of_what_was_supplied():
    html = _render(
        [
            _row(
                "turn-partial",
                supplied=[_ref("m-1"), _ref("m-2")],
                capture_note=NOTE,
                observed_supplied_count=8,
                legacy_source_ids=["legacy-7"],
            )
        ]
    )
    text = _text(html)
    assert "2 references of 8 items supplied" in text
    assert "2 of them carry a reference" in text and "legacy-7" in text
    assert "Their references were not recorded" not in text
    # A conflict opens by default; a turn that merely lacks evidence does not.
    assert '<details class="lin-row">' in html
    conflict = _render([_row("t", state="conflicting_source", expected=[_ref("a")])])
    assert '<details class="lin-row" open>' in conflict
    assert 'data-tone="bad">Conflict' in conflict


def test_no_rows_says_what_was_not_captured():
    text = _text(_render([]))
    assert "Not captured for this trace" in text
    assert "Turns" not in text
