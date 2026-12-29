# Rose and Willem

[Protocol](PROTOCOL.md) · [Raw outputs with derivations](raw.json) · [Verification](verification.json)

ZERO's sparse grammar experiment has two channels. It does not change the neural checkpoint. The [decoder](https://github.com/atimics/zero/commit/9a3203ba512993df184e6091d1be56ac21358b74) was committed before the first performance. A fresh fit reproduced raw.json byte for byte.

* The factual channel uses an authored semantic adapter. It maps event kinds to concepts, argument roles, articles and tense features. There are three explicit morphology exceptions. Local head and dependent order comes from observed dependency trees. The same recursive linearizer handles a belief about a promise and a later discovery about it. It cannot infer event meaning from arbitrary prose.
* The lyric channel receives only unordered topic words from each event kind. It does not see which character is responsible, polarity or the truth of a belief. A sparse hidden Markov model tags literary lines. Adjacent tag associations induce binary trees. Each output starts with a learned line and replaces two disjoint subtrees from separate training lines with compatible tag spans. It ranks proposals by lexical probability, estimated syllables and topical fit. This reuses corpus syntax, without manually supplied line frames. Subtrees are statistical chunks, not guaranteed syntactic constituents. The verse can contradict the simulation.

The audit reconstructs all 14 lines from training coordinates, validates subtree tags, checks role swaps and rejects five-word matches against the complete literary sources across line breaks. This copy check does not establish originality. Traces are zero-based half-open spans with one-based source line numbers. Both timelines include the same four opening lines.

## Measures

On annotated UD test data, 7,111 of 7,584 eligible local nonleaf structures had a known production. Of those, 6,492 had exact order. These scores assume known roles and head tags. Duplicate relation labels and punctuation are excluded. The head-first diagnostic in syntax-test.json counts head-initial targets, not a full ordering baseline.

On 6,593 held-out literary lines the lexical bigram preference test scored 5,503 equivalent correct responses. Adding tag associations scored 5,647. One randomly drawn swap per line, half credit for ties. This tests word order, not meaning or poetic quality. The two scores are from check.py, not a comparison of two complete decoders.

## Reproduce

Use Python 3.12. Run from this directory. The bundled case is the exact simulation record from the previous run. With the released weights extracted into /tmp/compose, only perform.py and audit.py are required.

```sh
git clone https://github.com/UniversalDependencies/UD_English-EWT.git /tmp/ewt
git -C /tmp/ewt checkout 491be069d36e378f67c29f183699eea88308ea42
python3 ../century/verse.py ../../corpus /tmp/verse.jsonl
python3 syntax.py /tmp/ewt /tmp/compose
python3 lyric.py /tmp/verse.jsonl /tmp/compose
python3 check.py /tmp/verse.jsonl /tmp/compose
python3 perform.py case.jsonl /tmp/compose
python3 audit.py /tmp/compose
cmp raw.json /tmp/compose/raw.json
python3 -B -m unittest
```

[Universal Dependencies English Web Treebank v2.18](https://github.com/UniversalDependencies/UD_English-EWT/tree/491be069d36e378f67c29f183699eea88308ea42) annotations © 2013–2021 The Board of Trustees of the Leland Stanford Junior University. Annotation-derived counts and rule traces are adapted under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). No underlying UD sentences are bundled. The literary partition uses Shakespeare and Blake in the repository.
