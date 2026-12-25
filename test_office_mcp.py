"""Tests of the MCP server and client (Lab 15): the messages, the two kinds of errors, a person's yes, and the real pipe."""
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

import office_mcp as m
import umufasha as u

HERE = Path(__file__).parent


def raw(server, method, version=m.VERSION, client=None, **params):
    about = {m.KEY + "protocolVersion": version, m.KEY + "clientCapabilities": client or {}}
    return json.loads(server.answer(json.dumps({"jsonrpc": "2.0", "id": 7, "method": method, "params": {**params, "_meta": about}})))


def test_discover_and_list():
    server = m.Server(u.Office())
    found = raw(server, "server/discover")["result"]
    assert found["supportedVersions"] == ["2026-07-28"] and found["resultType"] == "complete"
    tools = raw(server, "tools/list")["result"]["tools"]
    assert [t["name"] for t in tools] == sorted(t["name"] for t in tools) and len(tools) == 7
    assert all(t["inputSchema"]["type"] == "object" for t in tools)


@pytest.mark.parametrize("line, code", [
    ("hello", -32700),
    (json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}), -32601),
    (json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}), -32022),
])
def test_wrong_requests_are_refused(line, code):
    assert json.loads(m.Server(u.Office()).answer(line))["error"]["code"] == code


def test_a_notification_gets_no_answer():
    assert m.Server(u.Office()).answer('{"jsonrpc": "2.0", "method": "notifications/cancelled"}') is None


def test_two_kinds_of_errors():
    server = m.Server(u.Office())
    assert raw(server, "tools/call", name="joke", arguments={})["error"]["code"] == -32602       # for the program
    found = raw(server, "tools/call", name="application_status", arguments={"reference": "1007"})["result"]
    assert found["isError"] and "is not a reference" in found["content"][0]["text"]                # for the model


def test_through_the_client_every_tool_gives_the_same_as_before():
    client, office = m.Client(m.Server(u.Office()).answer), u.Office()
    for name, arguments in (("application_status", {"reference": "APP-1007"}),
                            ("list_slots", {"office": "Gasabo", "date": "2026-12-14"}),
                            ("book_appointment", {"reference": "APP-1011", "date": "2026-12-14", "time": "09:30"}),
                            ("send_sms", {"reference": "APP-1004", "text": "Muraho"})):
        assert client.call(name, arguments) == u.call(office, name, arguments, u.SIMPLE_TOOLS)


def test_a_person_must_say_yes():
    office, asked = u.Office(), []
    slot = office.bookings["APP-1004"]
    no = m.Client(m.Server(office).answer, ask=lambda question: asked.append(question))
    assert "said no" in no.call("cancel_booking", {"reference": "APP-1004"})["error"]
    assert office.bookings["APP-1004"] == slot and "APP-1004" in asked[0]
    yes = m.Client(m.Server(office).answer, ask=lambda question: True)
    assert "error" not in yes.call("cancel_booking", {"reference": "APP-1004"})
    assert "APP-1004" not in office.bookings


def test_a_client_that_cannot_ask_is_refused():
    with pytest.raises(m.ProtocolError, match="-32021"):
        m.Client(m.Server(u.Office()).answer).call("cancel_booking", {"reference": "APP-1004"})


def test_a_yes_counts_for_one_call_only():
    clock = [1000.0]
    office = u.Office()
    server = m.Server(office, now=lambda: clock[0])
    can = {"elicitation": {}}
    state = raw(server, "tools/call", client=can, name="cancel_booking", arguments={"reference": "APP-1004"})["result"]["requestState"]
    yes = {"sure": {"action": "accept", "content": {"yes": True}}}
    other = raw(server, "tools/call", client=can, name="cancel_booking", arguments={"reference": "APP-1012"}, requestState=state,
                inputResponses=yes)["result"]
    assert other["resultType"] == "input_required" and "APP-1012" in office.bookings       # a yes for another citizen
    forged = state[:-1] + ("0" if state[-1] != "0" else "1")
    for bad in (forged, "", "abc", "abc.def"):
        assert raw(server, "tools/call", client=can, name="cancel_booking", arguments={"reference": "APP-1004"}, requestState=bad,
                   inputResponses=yes)["result"]["resultType"] == "input_required"
    clock[0] += 601                                                                          # too late
    late = raw(server, "tools/call", client=can, name="cancel_booking", arguments={"reference": "APP-1004"}, requestState=state,
               inputResponses=yes)["result"]
    assert late["resultType"] == "input_required" and "APP-1004" in office.bookings


def test_the_client_checks_what_it_reads():
    with pytest.raises(m.ProtocolError, match="not a message"):
        m.Client(lambda line: "a log line").tools()
    with pytest.raises(m.ProtocolError, match="an answer to 6, and we asked 1"):
        m.Client(lambda line: json.dumps(m.result(6, tools=[]))).tools()


def test_the_pipe_answers_line_by_line():
    out = io.StringIO()
    line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": {m.KEY + "protocolVersion": m.VERSION}}})
    m.serve(m.Server(u.Office()), io.StringIO(line + "\n\n" + line + "\n"), out)
    assert len(out.getvalue().splitlines()) == 2


def test_as_its_own_program():
    process = subprocess.Popen([sys.executable, str(HERE / "office_mcp.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, encoding="utf-8", cwd=HERE)

    def send(line):
        process.stdin.write(line + "\n")
        process.stdin.flush()
        return process.stdout.readline()
    try:
        assert m.Client(send).call("application_status", {"reference": "APP-1007"})["reference"] == "APP-1007"
    finally:
        process.stdin.close()
        process.wait(timeout=10)
        process.stdout.close()
        process.stderr.close()
