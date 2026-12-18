"""Baza: answer questions from a set of public documents, quote the source, or say "not in the documents".

    python baza.py rwanda_docs.json "When is Umuganda held?"                          # words only, NumPy only
    python baza.py rwanda_docs.json "When is Umuganda held?" --models rag_vectors.json  # MiniLM + cross-encoder
    python baza.py rwanda_docs.json --evaluate questions.csv --scores sentence_scores.json --gate

rwanda_docs.json is a list of documents: {"id", "title", "url", "text"}, where headings in the text are
lines such as "== History ==". questions.csv has the columns id, question, doc, answer: `answer` is a short
piece of text that a correct source contains, and an empty `doc` marks a question the documents cannot answer.

Baza retrieves with BM25 (keyword search written in NumPy) and answers *extractively*: it quotes the sentence
that best matches the question and cites where it comes from. No language model is needed; one can be added
on top (it then has to answer from the quoted sources only).

A `Desk` is one configuration, served and evaluated as it is: words only, or ranked by two models (`Models`, or
`RecordedScores` replaying their scores), optionally with a writer whose replies go out only when every claim traces
to a passage. `desk_report` and `gate_failures` decide whether a configuration may ship.
"""
import argparse
import base64
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

# ---------- documents
HEADING = re.compile(r"^(=+)\s*(.*?)\s*=+$")


def load_documents(path):
    """The documents in a JSON file: a list of {"id", "title", "url", "text"}."""
    docs = json.loads(Path(path).read_text(encoding="utf-8"))
    for doc in docs:
        missing = {"id", "title", "text"} - doc.keys()
        if missing:
            raise ValueError(f"document {doc.get('id', '?')} has no {', '.join(sorted(missing))}")
    return docs


def sections(text):
    """(heading path, text) for each section; headings are lines like '== Health ==' or '=== Malaria ==='."""
    path, lines, out = [], [], []
    for line in text.split("\n"):
        match = HEADING.match(line.strip())
        if match:
            if " ".join(lines).strip():
                out.append((" > ".join(path), " ".join(" ".join(lines).split())))
            depth = len(match.group(1)) - 1                     # '==' is level 1
            path = path[:depth - 1] + [match.group(2)]
            lines = []
        else:
            lines.append(line)
    if " ".join(lines).strip():
        out.append((" > ".join(path), " ".join(" ".join(lines).split())))
    return out


def chunk_document(doc, size=120, overlap=30):
    """Windows of `size` words that overlap by `overlap` words, never crossing a section heading."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    chunks = []
    for section, text in sections(doc["text"]):
        words = text.split()
        start = 0
        while True:
            chunks.append({"id": f"{doc['id']}#{len(chunks) + 1}", "doc": doc["id"], "title": doc["title"],
                           "section": section, "url": doc.get("url", ""),
                           "text": " ".join(words[start:start + size])})
            if start + size >= len(words):
                break
            start += size - overlap
    return chunks


def chunk_all(docs, size=120, overlap=30):
    return [chunk for doc in docs for chunk in chunk_document(doc, size, overlap)]


# ---------- search
STOP = set("""a an and are as at be been but by did do does for from had has have how i if in into is it its
of on or so than that the their there these this to was were what when where which who whom whose why will with
""".split())


def stem(word):
    """A light stemmer: 'covering', 'covered' and 'covers' all become 'cover'."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[:-len(suffix)]
    return word


def tokenize(text):
    """Lowercase words and numbers, stemmed, without the most common English words."""
    return [stem(w) for w in re.findall(r"\w+", text.lower()) if w not in STOP]


def build_index(chunks, k1=1.2, b=0.75):
    """A BM25 index: for every word, the chunks that contain it and the word's weight in each."""
    tokens = [tokenize(f"{c['title']} {c['section']} {c['text']}") for c in chunks]
    vocab, terms, where, counts = {}, [], [], []
    for j, words in enumerate(tokens):
        for word, count in Counter(words).items():
            terms.append(vocab.setdefault(word, len(vocab)))
            where.append(j)
            counts.append(count)
    order = np.argsort(np.array(terms), kind="stable")
    terms = np.array(terms)[order]
    where = np.array(where)[order]
    tf = np.array(counts, dtype=float)[order]
    starts = np.searchsorted(terms, np.arange(len(vocab) + 1))
    n, df = len(chunks), np.diff(starts)
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
    lengths = np.array([len(t) for t in tokens], dtype=float)
    norm = k1 * (1 - b + b * lengths[where] / lengths.mean())
    weight = idf[terms] * tf * (k1 + 1) / (tf + norm)
    return {"vocab": vocab, "idf": idf, "starts": starts, "where": where, "weight": weight, "n": n}


def scores(index, query):
    """The BM25 score of every chunk for a query."""
    total = np.zeros(index["n"])
    for word in set(tokenize(query)):
        t = index["vocab"].get(word)
        if t is not None:
            s, e = index["starts"][t], index["starts"][t + 1]
            total += np.bincount(index["where"][s:e], weights=index["weight"][s:e], minlength=index["n"])
    return total


def search(index, query, k=5, allowed=None):
    """The k best chunks as (chunk number, score), best first; chunks scoring 0 are left out.
    `allowed` (one True/False per chunk) keeps only the chunks the asker may read, before ranking (Lab 11)."""
    s = scores(index, query)
    if allowed is not None:
        s = np.where(allowed, s, 0.0)
    best = np.argsort(-s, kind="stable")[:k]
    return [(int(i), float(s[i])) for i in best if s[i] > 0]


# ---------- vectors
def unpack(packed):
    """Vectors stored as int8 rows with one scale per row (base64 text), back to float32."""
    raw = np.frombuffer(base64.b64decode(packed["int8"]), dtype=np.int8).reshape(packed["rows"], packed["dims"])
    return raw.astype(np.float32) * np.asarray(packed["scale"], dtype=np.float32)[:, None]


def normalise(vectors):
    """Each row divided by its length, so a dot product is the cosine."""
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def load_vectors(path, model="minilm"):
    """Chunk and question vectors computed offline (tools/rag_vectors.py), unit length, with their ids."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    packed = data["models"][model]
    return {"chunk_ids": data["chunk_ids"], "question_ids": data["question_ids"],
            "chunks": normalise(unpack(packed["chunks"])), "questions": normalise(unpack(packed["questions"]))}


def vector_search(chunk_vectors, query_vector, k=5):
    """The k chunks closest in meaning as (chunk number, cosine), best first."""
    similarity = chunk_vectors @ query_vector
    best = np.argsort(-similarity, kind="stable")[:k]
    return [(int(i), float(similarity[i])) for i in best]


# ---------- answer
NOT_FOUND = "Not in the documents."
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
YEAR = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")
NUMBER = re.compile(r"\d")
NAME = re.compile(r"\b[A-Z][a-z]+(?:[ -][A-Z][a-z]+)+")


def expected(question):
    """What kind of text answers the question: a year, a number, a name, or anything (None)."""
    q = question.lower()
    if q.startswith(("when", "since when")) or re.search(r"\b(which|what) (year|date)\b|\bon what date\b", q):
        return YEAR
    if re.match(r"how (many|much|long|large|deep|far|big|old)\b", q) or "what share" in q:
        return NUMBER
    if q.startswith("who"):
        return NAME
    return None


def weight_of(index, words):
    """The summed idf of the words the index knows: how much of the question they carry."""
    return sum(index["idf"][index["vocab"][w]] for w in words if w in index["vocab"])


def where_from(chunk):
    return chunk["title"] + (f" > {chunk['section']}" if chunk["section"] else "")


def answer(question, index, chunks, k=3, min_coverage=0.5, allowed=None):
    """The sentence that best answers the question, quoted from the k best chunks, with its source.
    A sentence scores the idf of the question's words it contains, 2 more if it holds the kind of
    text asked for (a year for 'when'), and 0.5 less per rank of its chunk. When the best sentence
    covers less than min_coverage of the question's weight, the answer is 'not in the documents'.
    `allowed` limits the search to the chunks the asker may read (see `readable`)."""
    hits = search(index, question, k, allowed)
    asked = set(tokenize(question))
    total = weight_of(index, asked)
    if not hits or total == 0:
        return {"answer": NOT_FOUND, "source": None, "coverage": 0.0, "passages": []}
    want = expected(question)
    best, best_value, best_cover = None, -1.0, 0.0
    for rank, (i, _) in enumerate(hits):
        for sentence in SENTENCE.split(chunks[i]["text"]):
            cover = weight_of(index, set(tokenize(sentence)) & asked)
            value = cover + (2.0 if want is not None and want.search(sentence) else 0.0) - 0.5 * rank
            if value > best_value:
                best, best_value, best_cover = (i, sentence), value, cover
    passages = [{"chunk": chunks[j]["id"], "where": where_from(chunks[j]), "url": chunks[j]["url"]} for j, _ in hits]
    coverage = round(best_cover / total, 4)
    if coverage < min_coverage:
        return {"answer": NOT_FOUND, "source": None, "coverage": coverage, "passages": passages}
    i, sentence = best
    return {"answer": sentence, "source": passages[[j for j, _ in hits].index(i)], "coverage": coverage,
            "passages": passages}


def best_quote(candidates, chunks, threshold):
    """The quoted answer from scored sentences, or 'not in the documents'. `candidates` are (chunk number, sentence
    number, score) triples from any sentence scorer (Lab 7: a cross-encoder reading the chunk's title and the
    sentence). Each sentence keeps its own chunk, so the citation always holds the quote (Lab 7's break). When no
    score reaches `threshold` the desk refuses (Lab 9 prices the threshold in wrong answers and wrong refusals)."""
    if not candidates:
        return {"answer": NOT_FOUND, "source": None, "score": None}
    i, n, score = max(candidates, key=lambda c: c[2])
    if score < threshold:
        return {"answer": NOT_FOUND, "source": None, "score": score}
    sentence = SENTENCE.split(chunks[i]["text"])[n]
    return {"answer": sentence, "source": {"chunk": chunks[i]["id"], "where": where_from(chunks[i]), "url": chunks[i]["url"]},
            "score": score}


# ---------- faithful
NUMBER_TEXT = re.compile(r"\d+(?:[.,]\d+)*")


def numbers(text):
    """The numbers written in a text, thousands commas removed: '1,000' and '1000' are the same number."""
    return {n.replace(",", "") for n in NUMBER_TEXT.findall(text)}


def claims(answer, headings=()):
    """The sentences of an answer, without citation marks like [2] and without copied heading lines
    ('Title > Section', or one of `headings`)."""
    lines = [re.sub(r"\[\d+\]", "", line).strip(" .:-") for line in answer.split("\n")]
    text = " ".join(line for line in lines if line and line not in headings and " > " not in line)
    return [s for s in SENTENCE.split(text) if tokenize(s)]


def trace(claim, passages, question="", min_share=0.7):
    """The (passage number, sentence number) of the one sentence of `passages` that supports a claim, or None.
    A sentence supports it when it holds at least `min_share` of the claim's own words (the words the question
    did not already say) and every number the claim states. The words must come from one sentence: words picked
    from different places do not make a supported claim (Lab 10's break)."""
    words = set(tokenize(claim)) - set(tokenize(question)) or set(tokenize(claim))
    stated = numbers(claim)
    best, best_share = None, 0.0
    for i, passage in enumerate(passages):
        for n, sentence in enumerate(SENTENCE.split(passage["text"])):
            share = len(words & set(tokenize(sentence))) / len(words)
            if share >= min_share and share > best_share and stated <= numbers(sentence):
                best, best_share = (i, n), share
    return best


def check_answer(answer, passages, question="", min_share=0.7):
    """Every claim of an answer with the sentence that supports it: [(claim, (passage, sentence) or None)].
    The answer is faithful to the passages when no claim maps to None. Faithful is not correct: a quote
    from the wrong passage is faithful and wrong."""
    headings = {where_from(p) for p in passages}
    return [(claim, trace(claim, passages, question, min_share)) for claim in claims(answer, headings)]


# ---------- access
def readable(chunks, owners, groups):
    """True for each chunk the asker may read: its document's owner (from `owners`, a document id -> group
    table; documents not in it are 'public') is one of the asker's groups. Pass it to `search` or `answer`
    as `allowed`, so other chunks are removed before ranking."""
    return np.array([owners.get(chunk["doc"], "public") in groups for chunk in chunks])


def cache_key(question, groups):
    """The key of a cached answer: the question in normal form *and* what the asker may read. A key made of
    the question alone serves one person's answer to everyone who asks the same thing (Lab 11's leak)."""
    return " ".join(re.findall(r"\w+", question.lower())), tuple(sorted(groups))


# ---------- fresh
def fingerprint(chunk):
    """A short hash of what a chunk says (title, section and text). Two chunks with the same fingerprint have the
    same content wherever they sit in the document, so an id like 'umuganda#4' is a position, the fingerprint is
    an identity (Lab 12's break)."""
    import hashlib
    content = "\n".join((chunk["title"], chunk["section"], chunk["text"]))
    return hashlib.sha1(content.encode("utf-8")).hexdigest()[:16]


def changes(old_chunks, new_chunks):
    """What re-indexing must do: positions in `new_chunks` whose content is already indexed ('kept') or new ('added'),
    and positions in `old_chunks` whose content is gone ('removed')."""
    before = {fingerprint(c) for c in old_chunks}
    after = {fingerprint(c) for c in new_chunks}
    return {"kept": [i for i, c in enumerate(new_chunks) if fingerprint(c) in before],
            "added": [i for i, c in enumerate(new_chunks) if fingerprint(c) not in before],
            "removed": [i for i, c in enumerate(old_chunks) if fingerprint(c) not in after]}


def refresh_vectors(old_chunks, old_vectors, new_chunks, encode):
    """Vectors for `new_chunks`, reusing the vector of every chunk whose content was already encoded and calling
    `encode` (a list of texts -> an array of vectors) only for the rest. Returns (vectors, number encoded).
    The BM25 index is simply rebuilt: its weights depend on every chunk, and rebuilding takes a fraction of a second."""
    known = {fingerprint(c): v for c, v in zip(old_chunks, old_vectors)}
    todo = [i for i, c in enumerate(new_chunks) if fingerprint(c) not in known]
    fresh = encode([new_chunks[i]["text"] for i in todo]) if todo else []
    made = dict(zip(todo, fresh))
    vectors = np.array([made[i] if i in made else known[fingerprint(c)] for i, c in enumerate(new_chunks)])
    return vectors, len(todo)


# ---------- models
class RecordedScores:
    """The two-stage search's results computed offline (sentence_scores.json, Labs 6-7): for each known question,
    its 5 best passages and every sentence's cross-encoder score with its title. Replays them, so the model desk can
    be tested and gated without downloading a model. An unknown question gives None."""
    name = "recorded scores"

    def __init__(self, path, questions):
        data = json.loads(Path(path).read_text(encoding="utf-8"))["questions"]
        self.by_text = {q["question"]: data[q["id"]] for q in questions if q["id"] in data}

    def rank(self, question):
        found = self.by_text.get(question)
        return None if found is None else (found["passages"], [(i, n, titled) for i, n, _, titled in found["sentences"]])


class Models:
    """The same two-stage search, live (pip install sentence-transformers; the models download once, about 180 MB).
    The question's MiniLM vector and BM25 scores are mixed 80/20 after scaling each to 0-1; the 20 best chunks are
    reranked by the cross-encoder; every sentence of the 5 best is scored with its chunk's title."""
    name = "models"

    def __init__(self, chunks, index, vectors_path, encoder="sentence-transformers/all-MiniLM-L6-v2",
                 cross="cross-encoder/ms-marco-MiniLM-L6-v2"):
        from sentence_transformers import CrossEncoder, SentenceTransformer
        vectors = load_vectors(vectors_path, "minilm")
        if vectors["chunk_ids"] != [c["id"] for c in chunks]:
            raise ValueError("the vectors were made for other chunks: encode the documents again")
        self.chunks, self.index, self.vectors = chunks, index, vectors["chunks"]
        self.encoder = SentenceTransformer(encoder, device="cpu")
        self.cross = CrossEncoder(cross, device="cpu", max_length=512)

    def rank(self, question):
        def scaled(s):
            return (s - s.min()) / (s.max() - s.min() + 1e-12)
        q = self.encoder.encode([question], normalize_embeddings=True)[0]
        mixed = 0.8 * scaled(self.vectors @ q) + 0.2 * scaled(scores(self.index, question))
        first = [int(i) for i in np.argsort(-mixed, kind="stable")[:20]]
        text = [f"{c['title']}. {c['section']}. {c['text']}" if c["section"] else f"{c['title']}. {c['text']}"
                for c in (self.chunks[i] for i in first)]
        relevance = self.cross.predict([(question, t) for t in text])
        passages = [first[j] for j in np.argsort(-np.asarray(relevance), kind="stable")[:5]]
        items = [(i, n, s) for i in passages for n, s in enumerate(SENTENCE.split(self.chunks[i]["text"]))]
        titled = self.cross.predict([(question, f"{self.chunks[i]['title']}. {s}") for i, _, s in items])
        return passages, [(i, n, round(float(t), 3)) for (i, n, _), t in zip(items, titled)]


# ---------- writer
WRITER_SYSTEM = ("You answer questions for a public information desk using only the numbered passages given. "
                 "Answer in one sentence and end it with the number of the passage you used, like [2]. "
                 'If the passages do not contain the answer, reply exactly: Not in the documents.')


class RecordedReplies:
    """Replies a language model gave before (Lab 8), keyed by question and passages: for tests and offline
    evaluation. Asked with other passages than the ones recorded, it has no reply."""
    name = "recorded replies"

    def __init__(self, calls, questions):
        text = {q["id"]: q["question"] for q in questions}
        self.replies = {(text[c["id"]], tuple(c["passages"])): c["output"] for c in calls
                        if c["mode"] == "passages" and c["id"] in text}

    def write(self, question, passages):
        return self.replies.get((question, tuple(p["number"] for p in passages)))


class ChatServer:
    """Any server with an OpenAI-compatible /v1/chat/completions endpoint (a local llama.cpp or Ollama server).
    Any error gives no reply, and the desk then quotes."""
    name = "chat server"

    def __init__(self, url, model, timeout=60):
        self.url, self.model, self.timeout = url.rstrip("/") + "/v1/chat/completions", model, timeout

    def write(self, question, passages):
        import urllib.request
        listed = "\n\n".join(f"[{n}] {p['where']}\n{p['text']}" for n, p in enumerate(passages, 1))
        body = json.dumps({"model": self.model, "temperature": 0, "max_tokens": 120, "messages": [
            {"role": "system", "content": WRITER_SYSTEM},
            {"role": "user", "content": f"Passages:\n\n{listed}\n\nQuestion: {question}"}]}).encode()
        request = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read())["choices"][0]["message"]["content"]
        except Exception:                                       # noqa: BLE001 - the desk must keep answering
            return None


# ---------- desk
class Desk:
    """One configuration of Baza, served and evaluated as it is. Without a ranker it searches by words and quotes
    by the word rule (NumPy only). With a ranker (RecordedScores or Models) it quotes the best-scoring sentence of
    the k best passages, or refuses below `threshold` (Lab 9). With a writer, the writer may answer in its own words
    when the desk has a quote, and its reply goes out only if every claim traces to a sentence of the passages it
    was given (Lab 10); otherwise the visitor gets the quote."""

    def __init__(self, chunks, index, ranker=None, writer=None, k=3, threshold=4.0, min_coverage=0.5, min_share=0.7):
        self.chunks, self.index, self.ranker, self.writer = chunks, index, ranker, writer
        self.k, self.threshold, self.min_coverage, self.min_share = k, threshold, min_coverage, min_share

    def describe(self):
        how = f"words, k={self.k}, min_coverage={self.min_coverage}" if self.ranker is None else \
            f"{self.ranker.name}, k={self.k}, threshold={self.threshold}"
        return how + (f", writer: {self.writer.name}" if self.writer else "")

    def ask(self, question, allowed=None):
        ranked = None if self.ranker is None else self.ranker.rank(question)
        if ranked is None:
            result = answer(question, self.index, self.chunks, self.k, self.min_coverage, allowed)
            hits = [i for i, _ in search(self.index, question, self.k, allowed)]
        else:
            passages, sentences = ranked
            hits = [i for i in passages if allowed is None or allowed[i]][:self.k]
            result = best_quote([s for s in sentences if s[0] in hits], self.chunks, self.threshold)
            result["passages"] = [{"chunk": self.chunks[i]["id"], "where": where_from(self.chunks[i]),
                                   "url": self.chunks[i]["url"]} for i in hits]
        result = {**result, "written": False, "fallback": None}
        if self.writer is None or result["source"] is None:
            return result
        given = [{"number": i, "where": where_from(self.chunks[i]), "text": self.chunks[i]["text"]} for i in hits]
        try:
            reply = self.writer.write(question, given)
        except Exception:                                       # noqa: BLE001 - a broken writer never breaks the desk
            reply = None
        if not reply or not reply.strip():
            return {**result, "fallback": "no reply"}
        if reply.strip().rstrip(".") == NOT_FOUND.rstrip("."):
            return {**result, "fallback": "the writer refused"}
        checked = check_answer(reply, [self.chunks[i] for i in hits], question, self.min_share)
        if not checked:
            return {**result, "fallback": "no claim in the reply"}
        if any(support is None for _, support in checked):
            return {**result, "fallback": "a claim no passage supports"}
        return {**result, "answer": reply.strip(), "written": True,
                "support": [(claim, self.chunks[hits[p]]["id"], n) for claim, (p, n) in checked]}


def desk_report(desk, questions):
    """The desk as served, on labelled questions: right, wrong and refused answers, unanswerable questions answered,
    written answers and fallbacks, and the cost per question (3 per wrong answer, 1 per wrong refusal)."""
    counts = Counter()
    for q in questions:
        result = desk.ask(q["question"])
        if result["written"]:
            counts["written"] += 1
        elif result["fallback"]:
            counts["fallback: " + result["fallback"]] += 1
        if not q["doc"]:
            counts["silent answered" if result["source"] else "silent refused"] += 1
        elif result["source"] is None:
            counts["refused"] += 1
        else:
            counts["right" if q["answer"] in result["answer"] else "wrong"] += 1
    answerable = sum(1 for q in questions if q["doc"])
    cost = 3 * (counts["wrong"] + counts["silent answered"]) + counts["refused"]
    return {"desk": desk.describe(), "questions": len(questions), "answerable": answerable,
            **{k: counts[k] for k in ("right", "wrong", "refused", "silent answered", "silent refused")},
            "right_share": round(counts["right"] / max(answerable, 1), 4), "cost": round(cost / max(len(questions), 1), 4),
            **{k: v for k, v in sorted(counts.items()) if k == "written" or k.startswith("fallback")}}


def gate_failures(report, min_right=0.5):
    """Why the desk may not ship, as a list of reasons (empty: it may). It must answer at least `min_right` of the
    answerable questions right, and cost less than a desk that refuses everything (which costs 1 per answerable
    question): otherwise sending every visitor to a person would be better."""
    failures = []
    if report["right_share"] < min_right:
        failures.append(f"right answers {report['right_share']:.1%} < {min_right:.0%}")
    refuse_all = report["answerable"] / max(report["questions"], 1)
    if report["cost"] >= refuse_all:
        failures.append(f"cost {report['cost']:.2f} a question, not below {refuse_all:.2f} for refusing everything")
    return failures


# ---------- evaluate
def read_questions(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if rows and not {"question", "doc", "answer"} <= rows[0].keys():
        raise ValueError(f"{Path(path).name} needs the columns question, doc and answer")
    return rows


def is_relevant(chunk, question):
    """A chunk is relevant when it holds the whole labelled answer (any document that says it counts)."""
    return bool(question["answer"]) and question["answer"] in chunk["text"]


def evaluate(index, chunks, questions, k=5):
    """Hit rate and mean reciprocal rank at k over the answerable questions."""
    hits, reciprocal = 0, 0.0
    answerable = [q for q in questions if q["doc"]]
    if not answerable:
        raise ValueError("no answerable questions to evaluate (every 'doc' is empty)")
    for q in answerable:
        for rank, (i, _) in enumerate(search(index, q["question"], k), start=1):
            if is_relevant(chunks[i], q):
                hits += 1
                reciprocal += 1 / rank
                break
    return {"questions": len(answerable), f"hit_rate@{k}": round(hits / len(answerable), 4),
            f"mrr@{k}": round(reciprocal / len(answerable), 4)}


def answer_report(index, chunks, questions, **options):
    """How the desk does end to end: right quotes, wrong quotes and fallbacks, for both kinds of question."""
    counts = Counter()
    for q in questions:
        result = answer(q["question"], index, chunks, **options)
        if not q["doc"]:
            counts["unanswerable: said not in the documents" if result["source"] is None else "unanswerable: answered anyway"] += 1
        elif result["source"] is None:
            counts["answerable: said not in the documents"] += 1
        elif q["answer"] in result["answer"]:
            counts["answerable: quote holds the answer"] += 1
        else:
            counts["answerable: quote misses the answer"] += 1
    return dict(sorted(counts.items()))


# ---------- cli
def main(argv=None):
    parser = argparse.ArgumentParser(description="Answer questions from documents, with sources.")
    parser.add_argument("docs", help="JSON list of documents with id, title, url and text")
    parser.add_argument("question", nargs="?", help="a question in plain words")
    parser.add_argument("--evaluate", metavar="CSV", help="questions with labelled answers: print retrieval and answer scores")
    parser.add_argument("-k", type=int, default=3, help="passages to read and quote from (default 3)")
    parser.add_argument("--min-coverage", type=float, default=0.5,
                        help="words desk: answer only when the quoted sentence carries this share of the question (0-1)")
    parser.add_argument("--models", metavar="VECTORS", help="rank with MiniLM and the cross-encoder (needs "
                        "sentence-transformers), using the chunk vectors in this rag_vectors.json")
    parser.add_argument("--scores", metavar="JSON", help="with --evaluate: replay recorded model scores (sentence_scores.json)")
    parser.add_argument("--threshold", type=float, default=4.0, help="model desk: refuse below this sentence score")
    parser.add_argument("--writer-url", help="an OpenAI-compatible server that may write answers, held to the passages")
    parser.add_argument("--writer-model", default="local", help="the model name to send to --writer-url")
    parser.add_argument("--gate", action="store_true", help="with --evaluate: exit 1 if the desk may not ship")
    args = parser.parse_args(argv)
    try:
        chunks = chunk_all(load_documents(args.docs))
        index = build_index(chunks)
        questions = read_questions(args.evaluate) if args.evaluate else []
        ranker = (RecordedScores(args.scores, questions) if args.scores else
                  Models(chunks, index, args.models) if args.models else None)
        writer = ChatServer(args.writer_url, args.writer_model) if args.writer_url else None
        desk = Desk(chunks, index, ranker, writer, k=args.k, threshold=args.threshold, min_coverage=args.min_coverage)
        if args.evaluate:
            report = desk_report(desk, questions)
            failures = gate_failures(report)
            print(json.dumps({**report, "retrieval (words)": evaluate(index, chunks, questions, k=args.k),
                              "gate": failures or "passes"}, indent=1))
            if args.gate and failures:
                print("baza: the desk may not ship: " + "; ".join(failures), file=sys.stderr)
                return 1
        elif args.question:
            result = desk.ask(args.question)
            print(result["answer"])
            if result["written"]:
                for claim, chunk, n in result["support"]:
                    print(f"  supported by sentence {n + 1} of [{chunk}]")
            elif result["source"]:
                print(f"Source: {result['source']['where']} ({result['source']['url']})")
            for passage in result["passages"]:
                print(f"  read: {passage['where']} [{passage['chunk']}]")
        else:
            parser.error("give a question or --evaluate questions.csv")
    except (OSError, ValueError, ImportError) as error:
        print(f"baza: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
