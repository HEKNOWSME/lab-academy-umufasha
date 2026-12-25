"""The office's tools for every agent: an MCP server and a client, written by hand (agent-labs, Lab 15).

    python office_mcp.py                    the server on standard input and output, one JSON message per line

It speaks the Model Context Protocol of 28 July 2026 (https://modelcontextprotocol.io/specification/2026-07-28): there is no
opening handshake, every request carries its version and what its client can do. Standard library and umufasha.py only.
"""
import base64
import hashlib
import hmac
import json
import secrets
import sys
import time

from umufasha import SIMPLE_TOOLS, Office, call

# ---------- messages
VERSION = "2026-07-28"                                                  # the version of the protocol that we speak
KEY = "io.modelcontextprotocol/"


def result(number, **content):
    """The answer to request `number`."""
    return {"jsonrpc": "2.0", "id": number, "result": {"resultType": "complete", **content}}


def refusal(number, code, message, **data):
    """The request itself is wrong. This is for the program on the other side, not for its model."""
    return {"jsonrpc": "2.0", "id": number, "error": {"code": code, "message": message, **({"data": data} if data else {})}}


# ---------- server
class Server:
    """The tools of one office for any MCP client. It remembers nothing about its clients: each line of text holds all
    that is needed to answer it. A tool in `ask_first` runs only after a person said yes."""

    def __init__(self, office, tools=SIMPLE_TOOLS, ask_first=("cancel_booking",), secret=b"change me", now=time.time):
        self.office, self.tools, self.ask_first, self.secret, self.now = office, tools, ask_first, secret, now

    def answer(self, line):
        """One line of text in, one line of text out (None for a message that wants no answer)."""
        try:
            message = json.loads(line)
        except ValueError:
            return json.dumps(refusal(None, -32700, "this is not JSON"))
        if "id" not in message:
            return None
        number, params = message["id"], message.get("params") or {}
        about = params.get("_meta") or {}
        methods = {"server/discover": self.discover, "tools/list": self.list_tools, "tools/call": self.call_tool}
        if message.get("method") not in methods:
            reply = refusal(number, -32601, f"unknown method {message.get('method')!r}")
        elif about.get(KEY + "protocolVersion") != VERSION:
            reply = refusal(number, -32022, "Unsupported protocol version", supported=[VERSION],
                            requested=str(about.get(KEY + "protocolVersion")))
        else:
            reply = methods[message["method"]](number, params, about.get(KEY + "clientCapabilities") or {})
        return json.dumps(reply, ensure_ascii=False)

    def discover(self, number, params, client):
        return result(number, supportedVersions=[VERSION], capabilities={"tools": {}}, ttlMs=3_600_000, cacheScope="public",
                      instructions="The tools of a district office. A reference looks like APP-1042.",
                      _meta={KEY + "serverInfo": {"name": "district-office", "version": "1.0.0"}})

    def list_tools(self, number, params, client):
        """What each tool is called, what it does and what it needs, always in the same order."""
        tools = [{"name": f["name"], "description": f["description"], "inputSchema": f["parameters"]}
                 for f in sorted((t["function"] for t in self.tools), key=lambda f: f["name"])]
        return result(number, tools=tools, ttlMs=300_000, cacheScope="public")

    def call_tool(self, number, params, client):
        name, arguments = params.get("name"), params.get("arguments") or {}
        if name not in {t["function"]["name"] for t in self.tools}:
            return refusal(number, -32602, f"Unknown tool: {name}")
        if name in self.ask_first:
            if "elicitation" not in client:                              # this client cannot ask a person
                return refusal(number, -32021, "This tool needs a person's yes", requiredCapabilities={"elicitation": {}})
            if not self.is_ours(params.get("requestState"), name, arguments):
                return {"jsonrpc": "2.0", "id": number, "result": self.question(name, arguments)}
            said = (params.get("inputResponses") or {}).get("sure") or {}
            if said.get("action") != "accept" or not (said.get("content") or {}).get("yes"):
                return self.outcome(number, {"error": "a person said no; nothing was changed"})
        return self.outcome(number, call(self.office, name, arguments, self.tools))

    @staticmethod
    def outcome(number, found):
        """What the tool gave back. A mistake that the model can repair is a normal answer with isError."""
        return result(number, content=[{"type": "text", "text": json.dumps(found, ensure_ascii=False)}], isError="error" in found)

    # A question for a person. The server forgets the call, so the client must bring everything back: the state.
    def question(self, name, arguments):
        what = ", ".join(f"{k} {v}" for k, v in arguments.items())
        form = {"type": "object", "properties": {"yes": {"type": "boolean", "description": "Do it"}}, "required": ["yes"]}
        return {"resultType": "input_required", "requestState": self.sign(name, arguments, self.now() + 600),
                "inputRequests": {"sure": {"method": "elicitation/create", "params": {
                    "mode": "form", "message": f"{name} for {what}: are you sure?", "requestedSchema": form}}}}

    def sign(self, name, arguments, until):
        """Tool, arguments and end time as text, with a signature that only this server can make."""
        text = base64.urlsafe_b64encode(json.dumps([name, arguments, until], sort_keys=True).encode()).decode()
        return text + "." + hmac.new(self.secret, text.encode(), hashlib.sha256).hexdigest()

    def is_ours(self, state, name, arguments):
        """Did we write this state, for exactly this call, and is it still fresh? The client may have changed it."""
        text, _, signature = (state or "").partition(".")
        if not hmac.compare_digest(signature, hmac.new(self.secret, text.encode(), hashlib.sha256).hexdigest()):
            return False
        asked_name, asked_arguments, until = json.loads(base64.urlsafe_b64decode(text))
        return (asked_name, asked_arguments) == (name, arguments) and self.now() < until


# ---------- client
class ProtocolError(Exception):
    """The server refused the request itself. Our program must repair this; the model cannot."""


class Client:
    """Any program that wants to use tools. `send` takes a line of text and returns the server's line. `ask` shows a
    question to a person and returns True or False; without it, tools that need a yes are refused."""

    def __init__(self, send, ask=None, version=VERSION):
        self.send, self.ask, self.version, self.number = send, ask, version, 0

    def request(self, method, **params):
        """One request with everything the server must know, and the result that belongs to it."""
        self.number += 1
        about = {KEY + "protocolVersion": self.version, KEY + "clientInfo": {"name": "umufasha", "version": "2.0.0"},
                 KEY + "clientCapabilities": {"elicitation": {}} if self.ask else {}}
        line = json.dumps({"jsonrpc": "2.0", "id": self.number, "method": method, "params": {**params, "_meta": about}},
                          ensure_ascii=False)
        text = self.send(line)
        try:
            reply = json.loads(text)
        except ValueError:
            raise ProtocolError(f"not a message: {text.strip()[:60]!r}") from None
        if reply.get("id") != self.number:
            raise ProtocolError(f"an answer to {reply.get('id')!r}, and we asked {self.number}")
        if "error" in reply:
            raise ProtocolError(f"{reply['error']['code']}: {reply['error']['message']}")
        return reply["result"]

    def tools(self):
        return self.request("tools/list")["tools"]

    def call(self, name, arguments):
        """Run a tool. When the server first needs a person's answer, ask the person, then send the call again."""
        more = {}
        for _ in range(3):
            found = self.request("tools/call", name=name, arguments=arguments, **more)
            if found.get("resultType", "complete") == "complete":
                return json.loads(found["content"][0]["text"])
            answers = {key: {"action": "accept", "content": {"yes": True}} if self.ask(wish["params"]["message"])
                       else {"action": "decline"} for key, wish in found["inputRequests"].items()}
            more = {"inputResponses": answers, "requestState": found["requestState"]}
        raise ProtocolError("the server asked three times")


# ---------- pipe
def serve(server, lines=sys.stdin, out=sys.stdout):
    """The server as its own program: each line that comes in gets one line back. Only messages may go to `out`; a log
    line goes to sys.stderr."""
    for line in lines:
        if line.strip():
            reply = server.answer(line)
            if reply is not None:
                print(reply, file=out, flush=True)


if __name__ == "__main__":
    print("the office's MCP server is ready", file=sys.stderr)
    serve(Server(Office(), secret=secrets.token_bytes(32)))             # several copies would have to share one secret
