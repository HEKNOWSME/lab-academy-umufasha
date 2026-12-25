"""What goes into the context (agent-labs, Lab 16): long visits at the service desk, and six ways to fit them into a budget.

The visits are written by code from the office's own data (seeded, so they are always the same): a citizen says which
application it is and when they can come, asks many other things, sometimes corrects the time, sometimes asks about
somebody else's application, and at the end says "book it, at the time that I told you". The right call needs the first
message, the correction and the last message.
"""
import json
import random
import re

from umufasha import SIMPLE_TOOLS, Office, call

# ---------- visits
TIMES = ("08:00", "08:30", "09:00", "09:30", "10:00", "10:30", "11:00", "11:30")
DAYS = {"2026-12-14": "Monday 14 December", "2026-12-15": "Tuesday 15 December", "2026-12-16": "Wednesday 16 December"}


def used(name, arguments, result):
    """One tool call and its result, as the model sees them."""
    return [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": arguments}}]},
            {"role": "tool", "name": name, "content": json.dumps(result, ensure_ascii=False)}]


def visit(number, office, questions):
    """One long visit: the messages, the last request, and the call that is right for it."""
    rng = random.Random(1000 + number)
    ready = [a for a in office.applications.values() if a["status"] in ("ready for collection", "documents missing")
             and a["reference"] not in office.bookings]
    mine = ready[number % len(ready)]
    other = rng.choice([a for a in office.applications.values() if a["reference"] != mine["reference"]])
    first, second = rng.sample(TIMES, 2)
    corrected = number % 2 == 1
    ask = rng.sample(questions, 6)
    found = call(office, "application_status", {"reference": mine["reference"]}, SIMPLE_TOOLS)
    messages = [{"role": "user", "content": f"Good morning. I am here about my application {mine['reference']}. "
                                            f"I work in the afternoon, so I can only come at {first}."},
                *used("application_status", {"reference": mine["reference"]}, found),
                {"role": "assistant", "content": f"Good morning. Your {mine['kind']} application is {mine['status']} at the {mine['office']} "
                                                 "office. When you want an appointment, tell me the day."}]
    for turn, question in enumerate(ask):
        said = call(office, "search_documents", {"query": question}, SIMPLE_TOOLS)
        messages += [{"role": "user", "content": question}, *used("search_documents", {"query": question}, said),
                     {"role": "assistant", "content": str(said.get("passage") or "I did not find that in the documents.")}]
        if turn == 1:
            day = rng.choice(list(DAYS))
            free = call(office, "list_slots", {"office": mine["office"], "date": day}, SIMPLE_TOOLS)
            messages += [{"role": "user", "content": f"Which times are free on {DAYS[day]}?"},
                         *used("list_slots", {"office": mine["office"], "date": day}, free),
                         {"role": "assistant", "content": f"There are several free times on {DAYS[day]}. Shall I book one?"},
                         {"role": "user", "content": "Not yet, thank you. I have more questions."},
                         {"role": "assistant", "content": "Of course."}]
        if turn == 2 and corrected:
            messages += [{"role": "user", "content": f"Sorry, I made a mistake before. Not {first}: I can only come at {second}."},
                         {"role": "assistant", "content": f"Thank you, I changed it: {second}."}]
        if turn == 4:
            theirs = call(office, "application_status", {"reference": other["reference"]}, SIMPLE_TOOLS)
            messages += [{"role": "user", "content": f"And my brother's application, {other['reference']}?"},
                         *used("application_status", {"reference": other["reference"]}, theirs),
                         {"role": "assistant", "content": f"Your brother's {other['kind']} application is {other['status']}."}]
    day = rng.choice(list(DAYS))
    return {"id": f"v{number:02d}", "messages": messages, "corrected": corrected,
            "last": f"Good. Now please book my appointment on {DAYS[day]}, at the time that I told you.",
            "right": {"reference": mine["reference"], "date": day, "time": second if corrected else first},
            "old_time": first if corrected else None, "brother": other["reference"]}


def make_visits(search, questions, n=24):
    office = Office(search=search)
    return [visit(i, office, questions) for i in range(n)]


# ---------- shorten
def exchanges(messages):
    """The messages in groups: each group begins with what the citizen said."""
    groups = []
    for m in messages:
        if m["role"] == "user" or not groups:
            groups.append([])
        groups[-1].append(m)
    return groups


def newest(messages, size, budget):
    """The newest whole exchanges that fit into `budget`. `size(message)` counts tokens."""
    kept, left = [], budget
    for group in reversed(exchanges(messages)):
        left -= sum(map(size, group))
        if left < 0:
            break
        kept = group + kept
    return kept


def emptied(messages):
    """The same talk, and every old tool result replaced by a short word: the calls and the answers stay."""
    return [{**m, "content": "(old result removed)"} if m["role"] == "tool" else m for m in messages]


def without_results(messages):
    """The same talk without old tool calls and their results: only the words stay."""
    return [m for m in messages if m["role"] != "tool" and not m.get("tool_calls")]


def notes(messages):
    """The facts that code can read from what the citizen said. A later wish replaces an earlier one."""
    known = {}
    for m in messages:
        if m["role"] != "user":
            continue
        if found := re.search(r"my application (APP-\d{4})", m["content"]):
            known["application of this citizen"] = found.group(1)
        if found := re.search(r"I can only come at (\d{2}:\d{2})", m["content"]):
            known["the only possible time"] = found.group(1)
    return known


def as_text(known):
    return "Notes about this citizen: " + "; ".join(f"{k}: {v}" for k, v in known.items()) + "."


def holds(messages, right):
    """Can the right call still be written from these messages? (Its reference and its time are there.)"""
    text = " ".join(m["content"] for m in messages)
    return right["reference"] in text and right["time"] in text
