"""Read hash-pinned literary witnesses. Emit aggregate counts only.

From the root run python3 experiments/tongues/fit.py /path/to/texts > docs/readings.json.
Use the exact GITenberg Git blobs in sources.json named <id>.txt, without newline
conversion. Ranges are one-based, inclusive. Includes dialogue, verse and headings.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import re
import sys

HERE = Path(__file__).resolve().parent
SYMBOLS = "winter river bell scale shrine ink".split()
# A constrained lexicon for transitive symbolic predicates. The books supply
# the counts. Adjacency is lexical evidence only, not a syntactic parse.
VERBS = set("""held took brought carried kept marked broke made lost gave hid knew
meant recalled bore swallowed claimed sheltered saved buried guarded named
remembered covered washed raised opened closed crossed found struck
loved spared betrayed saw heard touched left demanded received returned
refused accepted followed feared filled revealed burned protected""".split())
WORD = re.compile(r"[a-z]+")
SPLIT = re.compile(r"[.!?]+[\"'”’]*\s+")
PRO = {"i", "we", "he", "she", "they", "it", "you"}


def bucket(n):
    return str(min(n // 6, 5))


def kind(words):
    return "p" if words[0] in PRO else "n"


def read(source, root):
    raw = (root / f"{source['id']}.txt").read_bytes()
    if hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != source["sha"]:
        raise ValueError(f"Unexpected Git blob for {source['title']}")
    lines = raw.decode().splitlines()
    body = "\n".join(lines[source["start"] - 1:source["end"]]).lower()
    if "gutenberg" in body:
        raise ValueError("Unexpected Gutenberg metadata")
    counts = Counter(WORD.findall(body))
    length = {k: [1] * 6 for k in "^012345"}
    joins = {k: {"and": 1, "but": 1} for k in ("pp", "pn", "np", "nn")}
    links = {s: {} for s in SYMBOLS}
    links["*"] = {v: counts[v] for v in sorted(VERBS) if counts[v]}
    # A wider lexical window gives more evidence than immediate neighbors.
    tokens = WORD.findall(body)
    for i, word in enumerate(tokens):
        if word in SYMBOLS:
            for v in tokens[max(0,i-6):i]+tokens[i+1:i+7]:
                if v in VERBS:
                    links[word][v] = links[word].get(v,0)+1
    for block in re.split(r"\n\s*\n", body):
        prior = "^"
        for sentence in SPLIT.split(block):
            tokens = WORD.findall(sentence)
            for s, v in re.findall(r"\b(" + "|".join(SYMBOLS) + r")\s+([a-z]+)\b", sentence):
                if v in VERBS:
                    links[s][v] = links[s].get(v, 0) + 1
            if not 3 <= len(tokens) <= 100:
                continue
            dest = bucket(len(tokens))
            length[prior][int(dest)] += 1
            prior = dest
            parts = re.split(r"\s+(and|but)\s+", sentence)
            for i in range(1, len(parts), 2):
                a, b = WORD.findall(parts[i - 1]), WORD.findall(parts[i + 1])
                if min(len(a), len(b)) >= 3:
                    joins[kind(a) + kind(b)][parts[i]] += 1
    return dict(id=source["id"], title=source["title"], author=source["author"],
                tokens=sum(counts.values()), words=counts, links=links,
                prose=dict(length=length, joins=joins))


def fit(root):
    books = [read(s, root) for s in json.loads((HERE / "sources.json").read_text())]
    df = Counter(w for b in books for w in b["words"])
    # Keep the full range of simulation vocabulary plus distinctive book terms.
    # Freeze this vocabulary via the nest revision used by the experiment.
    nest = (HERE.parents[1] / "docs/nest.mjs").read_text()
    terms = set(WORD.findall(" ".join(re.findall(r"'([^'\n]*)'", nest)).lower()))
    terms.update(SYMBOLS)
    for book in books:
        counts = book["words"]
        def score(w):
            return -counts[w] * math.log((1 + len(books)) / (1 + df[w])), w
        salient = sorted((w for w in counts if len(w) >= 3), key=score)[:175]
        book["words"] = {w: counts[w] for w in sorted(terms.union(salient)) if counts[w]}
    return books


if __name__ == "__main__":
    print(json.dumps(fit(Path(sys.argv[1])), separators=(",", ":")))
