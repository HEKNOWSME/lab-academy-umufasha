"""Tests of runs that survive a crash (Lab 17): killed at every moment, waiting for a person, half-written lines."""
import json
from pathlib import Path

import pytest

import journal as j
import umufasha as u

TASKS = json.loads((Path(__file__).parent / "tasks.json").read_text(encoding="utf-8"))
SOME = [next(t for t in TASKS if t["kind"] == k) for k in ("status", "slots", "book", "cancel", "remind", "handoff")]


def office():
    return u.Office(search=lambda q: {"answer": None, "source": None})


def test_without_a_crash_it_is_the_loop_of_lab_2():
    for t in SOME:
        a, b = office(), office()
        durable, plain = j.durable_run("r", t["request"], u.RulePlanner(), a, j.Journal()), u.run(t["request"], u.RulePlanner(), b)
        assert (durable["steps"], durable["reply"], a.state()) == (plain["steps"], plain["reply"], b.state())


@pytest.mark.parametrize("task", SOME, ids=lambda t: t["kind"])
def test_killed_at_every_moment_the_end_is_the_same(task):
    clean = office()
    want = j.durable_run("r", task["request"], u.RulePlanner(), clean, j.Journal())
    moments = 0
    for number in range(1, 50):
        desk, book = office(), j.Journal()
        trace, died = j.until_done(lambda now: j.durable_run("r", task["request"], u.RulePlanner(), desk, book, now=now), number)
        if died is None:
            break
        moments += 1
        assert desk.state() == clean.state() and trace["reply"] == want["reply"], died
    assert moments >= 6


def test_without_keys_a_message_goes_out_twice():
    task = next(t for t in SOME if t["kind"] == "remind")
    twice = 0
    for number in range(1, 20):
        desk, book = office(), j.Journal()
        j.until_done(lambda now: j.durable_run("r", task["request"], u.RulePlanner(), desk, book, now=now, keys=False), number)
        twice += len(desk.outbox) == 2
    assert twice == 1


def test_half_a_line_never_happened():
    book = j.Journal()
    book.write(kind="planned", step=0, reply="Muraho")
    whole = book.text
    broken = j.Journal(whole + '{"kind": "done", "st')
    assert broken.events() == j.Journal(whole).events()
    broken.write(kind="done", step=0)                                    # the next line must not be glued to the half one
    assert [e["kind"] for e in j.Journal(broken.text).events()] == ["planned", "done"]


def test_the_first_day_stays():
    book = j.Journal()
    assert book.begin(today="2026-12-09")["today"] == "2026-12-09" == j.Journal(book.text).begin(today="2026-12-11")["today"]


@pytest.mark.parametrize("yes", [True, False])
def test_a_run_waits_for_a_person_and_goes_on(yes):
    task = next(t for t in SOME if t["kind"] == "cancel")
    desk, book = office(), j.Journal()
    before = dict(desk.bookings)

    def go(text):
        return j.durable_run("r", task["request"], u.RulePlanner(), desk, j.Journal(text), ask_first=("cancel_booking",)), text
    first = j.durable_run("r", task["request"], u.RulePlanner(), desk, book, ask_first=("cancel_booking",))
    again = j.durable_run("r", task["request"], u.RulePlanner(), desk, book, ask_first=("cancel_booking",))
    assert first["stopped"] == again["stopped"] == "waiting" and desk.bookings == before
    assert sum(e["kind"] == "asked" for e in book.events()) == 1
    book.write(kind="answered", step=book.events()[-1]["step"], yes=yes)
    end = j.durable_run("r", task["request"], u.RulePlanner(), desk, book, ask_first=("cancel_booking",))
    assert end["stopped"] == "replied" and (desk.bookings != before) == yes
