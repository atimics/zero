"""Train-only byte merges, within lexical spans, with a lossless fallback."""
import collections
import functools
import heapq
import json
from pathlib import Path
import re
import struct
import sys

V = 2048
SPAN = re.compile(rb" ?[a-zA-Z]+| ?[^a-zA-Z\s]+|\s(?![a-zA-Z])|.", re.S)


def replace(seq, pair, new):
    out = []
    i = 0
    while i < len(seq):
        if seq[i:i+2] == pair:
            out.append(new)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


def fit(data, size=V):
    freq = collections.Counter(SPAN.findall(data))
    forms = {s: tuple(s) for s in freq}
    sites = collections.defaultdict(set)
    counts = collections.Counter()

    def update(s, sign):
        a = forms[s]
        pairs = collections.Counter(zip(a, a[1:]))
        for p, n in pairs.items():
            counts[p] += sign * n * freq[s]
            if sign > 0:
                sites[p].add(s)
            else:
                sites[p].discard(s)
        return pairs

    for s in forms:
        update(s, 1)
    heap = [(-n, p) for p, n in counts.items()]
    heapq.heapify(heap)
    merges = []
    while len(merges) < size-256:
        neg, p = heapq.heappop(heap)
        if counts[p] != -neg or neg == 0:
            continue
        changed = set()
        for s in sorted(sites[p]):
            changed.update(update(s, -1))
            forms[s] = replace(forms[s], p, 256+len(merges))
            changed.update(update(s, 1))
        for q in changed:
            if counts[q]:
                heapq.heappush(heap, (-counts[q], q))
        merges.append(p)
    return merges


class Codec:
    def __init__(self, merges):
        self.table = [bytes([i]) for i in range(256)]
        self.rules = {}
        for a, b in merges:
            self.rules[a, b] = len(self.table)
            self.table.append(self.table[a]+self.table[b])

    @functools.lru_cache(maxsize=100000)
    def piece(self, s):
        seq = tuple(s)
        while len(seq) > 1:
            best = min(((self.rules[p], p) for p in zip(seq, seq[1:]) if p in self.rules), default=None)
            if not best:
                break
            seq = replace(seq, best[1], best[0])
        return seq

    def encode(self, raw):
        return [i for s in SPAN.findall(raw) for i in self.piece(s)]

    def decode(self, ids):
        return b''.join(self.table[i] for i in ids)


def prepare(src, dest):
    dest.mkdir()
    merges = fit((src/'train').read_bytes())
    (dest/'merges.json').write_text(json.dumps(merges))
    codec = Codec(merges)
    with (dest/'meta').open('wb') as f:
        for s in codec.table:
            word = int(not s[:1].isalpha())
            clause = int(any(c in b'.,;:!?\n' for c in s))
            f.write(bytes([len(s), word, clause]))
    for name in ('train','valid','test'):
        raw = (src/name).read_bytes()
        ids = codec.encode(raw)
        if codec.decode(ids) != raw:
            raise ValueError(name)
        (dest/name).write_bytes(struct.pack(f'<{len(ids)}H', *ids))
        print(name, len(raw), len(ids), flush=True)


if __name__ == '__main__':
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
