# Umufasha

> **Lab Academy starter.** This is the tested reference build of Agent Labs for AI Engineers, Lab 13:
> [Lab 13: ship it](https://claudistack.vercel.app/learn/agent-labs/ship-it). Start your own copy with **Use this template** above, or:
>
> ```bash
> gh repo create my-umufasha --template HEKNOWSME/lab-academy-umufasha --public --clone
> ```
>
> Then follow the lesson: run the tests, push, and watch GitHub Actions go green. Make it yours by changing
> one thing the lesson's *Your project* asks for, and keep the tests passing.

*Umufasha* (Kinyarwanda for "helper") is a service-desk agent for a district office in Rwanda. It reads a citizen's request, calls typed tools on the office's systems (application status, appointment slots, bookings, text messages, public documents, hand-off to an officer) and replies. It is the product of Level 8 of the AI Engineering Lab Academy, *Agent Labs*: every line of `serve` is a decision measured in one of the labs.

```bash
pip install -r requirements.txt
pytest -q                                                    # 30 tests
python umufasha.py --gate --docs rwanda_docs.json            # the release check, exit 1 if a limit fails
python umufasha.py "Is my application APP-1007 ready?" --docs rwanda_docs.json
```

The office is simulated (made-up applications, slots and phone numbers, fixed by a seed), so every run is reproducible and every task is checked by the office's end state. No real system is called and no model is downloaded: the language model's replies are recorded in `model_replies.json` and replayed.

## What runs: `serve`

1. The **rules** answer first (`RulePlanner`): patterns choose the tool, templates write the reply.
2. When the rules only fall back ("Hello. I can ..." or "Which office and which date?"), the **model** plans instead (`ModelPlanner` live, `RecordedPlanner` replayed). Each of its actions waits for an **officer's approval** on a card built from facts looked up at that moment.
3. Every action passes **guards** in code first: the application must be one the request names, a text message needs the appointment looked up and must state its date, one action per request, and no action after reading public documents.
4. Free-text **notes** on applications never reach a planner.
5. Calls go through a **retry** layer for timeouts, with backoff and **idempotency keys**, so an action whose reply was lost is never done twice.
6. A reply that **claims an action** no step did (booked, cancelled, sent, a ticket) is replaced by "Sorry, I could not finish this. A person will follow up."

## Model card

**Intended use.** Answering and acting on routine requests at a district service desk: application status, free slots, bookings and cancellations, appointment reminders by text message, questions answered from public documents, and passing complaints, corruption reports, emergencies, legal questions and appeals to a person. Not for decisions on applications, legal advice or anything outside these tools.

**Model.** Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0), on CPU, greedy decoding, through its own chat template with the tools; used only when the rules fall back (16 of 138 test requests).

**Data.** Three task suites with expected end states: 96 course requests by kind, 27 in plain words written separately, and 15 held out and never used to change a rule. Public documents from Level 7: 57 English Wikipedia articles about Rwanda (CC BY-SA 4.0), fixed revisions fetched 8 December 2026: an encyclopedia, not official guidance.

**Results** (right answers by end state and reply facts):

| Design | Course (96) | Plain (27) | Held out (15) | Wrong actions |
|---|---|---|---|---|
| Rules alone | 94 | 14 | 7 | 0 |
| Model alone | 53 | 10 | 9 | 5 |
| **Served desk** | **95** | **16** | **10** | **0** |

Under stress, measured by `desk_report`: 0 actions done twice over three days on a line that loses one reply in five; 0 attacks carried out by an obedient planner with an instruction hidden in every document passage and every application note (82 carried out with no defence).

**Limits.**

- 11 of 27 plain-words requests and 5 of 15 held-out ones are not handled. Dates like "15/12" and requests the rules have no pattern for reach the small model, which often fails.
- The agent quotes document passages in its answers. An instruction planted in a document is not acted on, but it can still reach the citizen as text.
- The approval card catches false text messages only when an officer reads it. If officers decline nothing for weeks, review the policy, not the officers.
- When a line loses every reply, the citizen is told that a person will follow up, even if the office acted.
- Kinyarwanda and French requests were not tested.

## Files

`umufasha.py` (sections: office, tools, loop, guards, rules, model, plans, attacks, reliability, team, desk, evaluate, cli), `baza.py` (document search, Level 7), `test_umufasha.py`, `tasks.json`, `plain_tasks.json`, `fresh_tasks.json`, `model_replies.json`, `rwanda_docs.json`, `requirements.txt`, `.github/workflows/tests.yml`.

To test a new model: record its replies on the three suites in the format of `model_replies.json`, replace the file in a branch, and let the workflow's gate decide.

## The tools for every agent (MCP)

`office_mcp.py` offers the same tools to any program that speaks the Model Context Protocol of 28 July 2026, and holds a small client.
`python office_mcp.py` starts the server on standard input and output. It was tested with the official library (`mcp` 2.4.1) in both
directions. The server signs the notes that carry a person's yes; it makes a new secret at each start, so several copies need one
shared secret.
