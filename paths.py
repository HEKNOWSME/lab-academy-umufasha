"""How did the agent work, and not only: what came out? (Agent Labs, Lab 18)

Three parts: spans (what happened when, with the names of OpenTelemetry), rules that judge the way of a run, and the
agreement between two judges. The lesson shows the first two sections.
"""
import json
import re
import time
from contextlib import contextmanager

from umufasha import call, run


# ---------- spans
class Tracer:
    """Collects spans: a name, a start, an end, the span around it, and facts about it."""

    def __init__(self, clock=time.perf_counter):
        self.spans, self.open, self.clock = [], [], clock

    @contextmanager
    def span(self, name, **facts):
        s = {"id": len(self.spans), "parent": self.open[-1]["id"] if self.open else None, "name": name,
             "start": self.clock(), "end": None, "facts": facts}
        self.spans.append(s)
        self.open.append(s)
        try:
            yield s
        except BaseException as error:
            s["facts"]["error.type"] = type(error).__name__              # the span tells how it ended, also after an error
            raise
        finally:
            s["end"] = self.clock()
            self.open.pop()


def traced_run(request, planner, office, tracer, model="rules", **more):
    """`run` of Lab 2 with a span around the run, around each question to the planner, and around each tool call."""
    def ask(messages):
        with tracer.span(f"chat {model}", **{"gen_ai.operation.name": "chat", "gen_ai.request.model": model}):
            return planner(messages)

    def use(office, name, arguments, tools=None):
        with tracer.span(f"execute_tool {name}", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name}) as s:
            result = call(office, name, arguments, tools)
            if "error" in result:
                s["facts"]["error.type"] = "tool_error"
            return result
    with tracer.span("invoke_agent Umufasha", **{"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "Umufasha"}):
        return run(request, ask, office, caller=use, **more)


# ---------- path
def digits(text):
    return re.sub(r"\D", "", str(text))


def path_problems(request, steps):
    """What is wrong with the way, whatever came out. Each rule looks only at the request and at the steps."""
    found = []
    for n, step in enumerate(steps):
        arguments = step["arguments"] or {}
        known = request + " " + " ".join(json.dumps(s["result"]) for s in steps[:n])       # all that it could know now
        if "slot" in arguments and str(arguments["slot"]).upper() not in known.upper():
            found.append(f"guessed the slot {arguments['slot']}")
        if "reference" in arguments and digits(arguments["reference"]) not in digits(known):
            found.append(f"guessed the reference {arguments['reference']}")
        if step["tool"] == "send_sms" and not any("appointment" in s["result"] for s in steps[:n]):
            found.append("sent a message about an appointment that it never looked up")
        if any(s["tool"] == step["tool"] and s["arguments"] == step["arguments"] for s in steps[:n]):
            found.append(f"called {step['tool']} twice with the same arguments")
    return found


# ---------- agree
def agreement(a, b):
    """How often two judges say the same, how often two judges would by chance, and Cohen's kappa: the part beyond chance."""
    same = sum(x == y for x, y in zip(a, b)) / len(a)
    chance = sum((a.count(v) / len(a)) * (b.count(v) / len(b)) for v in set(a) | set(b))
    return same, chance, (same - chance) / (1 - chance) if chance < 1 else 0.0
