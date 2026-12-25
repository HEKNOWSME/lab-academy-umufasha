"""Runs that survive a crash (agent-labs, Lab 17): every step of a run is written down before and after it happens.

A journal is a text with one JSON event per line, and lines are only added. When a program dies, another one reads the journal and
goes on: what is written is not asked and not done again. The step that was started and not finished is done again with the same
key, so the office (Lab 11) does not do it twice.
"""
import json

from umufasha import SYSTEM, call, stop_reply


# ---------- crash
class Crash(BaseException):
    """The program dies here: the power, a new release, a full memory. Nothing after this line runs."""


MOMENTS = ("before the plan is written", "after the plan is written", "after the call, before it is written",
           "after the call is written")


def dies_at(number):
    """A `now(moment)` that kills the program the `number`-th time it is asked (0 = never)."""
    seen = [0]

    def now(moment):
        seen[0] += 1
        if seen[0] == number:
            raise Crash(moment)
    return now


# ---------- journal
class Journal:
    """The events of one run as lines of text. `text` is what is on the disk: it stays when the program dies."""

    def __init__(self, text=""):
        self.text = text[:text.rfind("\n") + 1]                          # half a line at the end never happened: cut it off

    def write(self, **event):
        self.text += json.dumps(event, ensure_ascii=False) + "\n"

    def events(self):
        return [json.loads(line) for line in self.text.splitlines()]

    def find(self, kind, step=None):
        return next((e for e in self.events() if e["kind"] == kind and e.get("step") == step), None)

    def begin(self, **facts):
        """The facts of the first start, such as the day. A later start gets the old facts back, not its own."""
        if self.find("started") is None:
            self.write(kind="started", **facts)
        return self.find("started")


# ---------- durable
def durable_run(name, request, planner, office, journal, now=lambda moment: None, keys=True, max_steps=6, ask_first=()):
    """The agent loop of Lab 2 with a journal. Start it again with the same journal after a crash, as often as needed.
    `keys`: give each call a name of its own, so that the office can see a call that it already did.
    `ask_first`: tools that wait for a person. The run ends with "waiting"; write an "answered" event, and start it again."""
    messages, steps = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": request}], []
    for n in range(max_steps):
        planned = journal.find("planned", n)
        if planned is None:                                              # nobody decided this step yet: ask the planner
            step = planner(messages)
            now(MOMENTS[0])
            journal.write(kind="planned", step=n, **step)
            now(MOMENTS[1])
            planned = journal.find("planned", n)
        if "reply" in planned:
            return {"steps": steps, "reply": planned["reply"], "stopped": "replied"}
        if planned["tool"] in ask_first and journal.find("answered", n) is None:
            if journal.find("asked", n) is None:
                journal.write(kind="asked", step=n)
            return {"steps": steps, "reply": None, "stopped": "waiting"}  # nothing runs while a person thinks
        done = journal.find("done", n)
        if done is None:                                                 # decided, and maybe done: we cannot know
            refused = planned["tool"] in ask_first and not journal.find("answered", n)["yes"]
            result = {"error": "a person said no; nothing was changed"} if refused else call(
                office, planned["tool"], planned["arguments"], key=f"{name}/{n}" if keys else None)
            now(MOMENTS[2])
            journal.write(kind="done", step=n, result=result)
            now(MOMENTS[3])
            done = journal.find("done", n)
        steps.append({"tool": planned["tool"], "arguments": planned["arguments"], "result": done["result"]})
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": planned["tool"], "arguments": planned["arguments"]}}]})
        messages.append({"role": "tool", "name": planned["tool"], "content": json.dumps(done["result"], ensure_ascii=False)})
    return {"steps": steps, "reply": stop_reply(steps), "stopped": "budget"}


# ---------- restart
def until_done(start, number):
    """Start the program, kill it once at moment `number`, and start it again. Returns the trace, and where it died."""
    try:
        return start(dies_at(number)), None
    except Crash as crash:
        return start(dies_at(0)), str(crash)
