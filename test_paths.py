"""Tests of the spans, the rules for the way of a run, and the agreement between judges (Lab 18)."""
import pytest

import paths as p
import umufasha as u


def office():
    return u.Office(search=lambda q: {"answer": None, "source": None})


def test_spans_know_their_parent_and_their_end():
    ticks = iter(range(100))
    tracer = p.Tracer(clock=lambda: next(ticks))
    trace = p.traced_run("What is the status of APP-1001?", u.RulePlanner(), office(), tracer)
    names = [s["name"] for s in tracer.spans]
    assert names == ["invoke_agent Umufasha", "chat rules", "execute_tool application_status", "chat rules"]
    assert [s["parent"] for s in tracer.spans] == [None, 0, 0, 0] and not tracer.open
    whole = tracer.spans[0]
    assert all(whole["start"] < s["start"] < s["end"] < whole["end"] for s in tracer.spans[1:])
    assert trace == u.run("What is the status of APP-1001?", u.RulePlanner(), office())      # watching changes nothing


def test_a_span_ends_also_after_an_error():
    tracer = p.Tracer()
    with pytest.raises(ZeroDivisionError):
        with tracer.span("outer"), tracer.span("inner"):
            1 / 0
    assert all(s["end"] is not None and s["facts"]["error.type"] == "ZeroDivisionError" for s in tracer.spans) and not tracer.open


def step(tool, result=None, **arguments):
    return {"tool": tool, "arguments": arguments, "result": result or {}}


def test_a_guess_is_a_value_that_nobody_gave():
    slots = step("list_slots", {"free": [{"slot": "KIC-1214-0900", "time": "09:00"}]}, office="Kicukiro", date="2026-12-14")
    book = step("book_slot", reference="APP-1007", slot="KIC-1214-0900")
    assert p.path_problems("Book Monday 9 for app 1007", [slots, book]) == []                # "app 1007" is the same number
    assert p.path_problems("Book Monday 9 for app 1007", [book, slots]) == ["guessed the slot KIC-1214-0900"]
    assert p.path_problems("Is it ready?", [step("application_status", reference="APP-1042")]) == ["guessed the reference APP-1042"]


def test_a_message_needs_the_appointment_first():
    look = step("application_status", {"appointment": "2026-12-10 at 08:30"}, reference="APP-1004")
    sms = step("send_sms", {"sent": True}, reference="APP-1004", text="See you today.")
    assert p.path_problems("Remind me, APP-1004", [look, sms]) == []
    assert len(p.path_problems("Remind me, APP-1004", [sms])) == 1
    assert p.path_problems("APP-1004?", [look, look]) == ["called application_status twice with the same arguments"]


def test_the_rules_planner_works_in_a_clean_way():
    import json
    from pathlib import Path
    tasks = json.loads((Path(__file__).parent / "tasks.json").read_text(encoding="utf-8"))
    for t in tasks:
        assert p.path_problems(t["request"], u.run(t["request"], u.RulePlanner(), office())["steps"]) == [], t["id"]


def test_kappa_is_zero_for_a_judge_that_always_says_yes():
    people = [True] * 8 + [False] * 2
    assert p.agreement(people, [True] * 10) == (0.8, 0.8, 0.0)
    assert p.agreement(people, people)[2] == 1.0
    same, chance, kappa = p.agreement([1, 1, 0, 0], [1, 0, 0, 1])
    assert (same, chance, kappa) == (0.5, 0.5, 0.0)
