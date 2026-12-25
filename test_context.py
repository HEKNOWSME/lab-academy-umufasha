"""Tests of the long visits and the ways to shorten them (Lab 16)."""
import context as c
import umufasha as u

QUESTIONS = [f"Question {i}?" for i in range(8)]


def visits():
    return c.make_visits(lambda q: {"answer": f"The answer to {q}", "source": "a page"}, QUESTIONS)


def size(message):
    return 10 + len(message["content"]) // 4 + len(str(message.get("tool_calls", ""))) // 4


def test_the_visits_are_the_same_every_time_and_the_right_call_works():
    first, again = visits(), visits()
    assert first == again and len(first) == 24 and sum(v["corrected"] for v in first) == 12
    for v in first:
        assert v["old_time"] != v["right"]["time"] and v["brother"] != v["right"]["reference"]
        assert u.validate("book_appointment", v["right"], u.SIMPLE_TOOLS) is None


def test_exchanges_begin_with_the_citizen_and_lose_nothing():
    for v in visits():
        groups = c.exchanges(v["messages"])
        assert all(g[0]["role"] == "user" for g in groups) and sum(groups, []) == v["messages"]


def test_newest_keeps_whole_exchanges_inside_the_budget():
    v = visits()[1]
    for budget in (0, 100, 400, 10_000):
        kept = c.newest(v["messages"], size, budget)
        assert sum(map(size, kept)) <= budget and v["messages"][len(v["messages"]) - len(kept):] == kept
        assert not kept or kept[0]["role"] == "user"
    assert c.newest(v["messages"], size, 10_000) == v["messages"]


def test_without_results_keeps_every_word_that_was_said():
    v = visits()[0]
    short = c.without_results(v["messages"])
    assert [m for m in short if m["role"] == "user"] == [m for m in v["messages"] if m["role"] == "user"]
    assert not any(m["role"] == "tool" or m.get("tool_calls") for m in short) and c.holds(short, v["right"])


def test_emptied_keeps_the_calls_and_does_not_touch_the_original():
    v = visits()[0]
    before = str(v["messages"])
    short = c.emptied(v["messages"])
    assert str(v["messages"]) == before and len(short) == len(v["messages"]) and c.holds(short, v["right"])
    assert {m["content"] for m in short if m["role"] == "tool"} == {"(old result removed)"}


def test_notes_follow_a_correction_and_ignore_the_brother():
    for v in visits():
        assert list(c.notes(v["messages"]).values()) == [v["right"]["reference"], v["right"]["time"]]
        assert v["right"]["time"] in c.as_text(c.notes(v["messages"]))
