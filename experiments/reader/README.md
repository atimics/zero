# ZERO · The Internal Reader

[Pre-performance freeze](https://github.com/atimics/zero/commit/b3338db302849770b17248f821c17a3da6c3fac8) · [Uncut performance](first100.txt) · [Controls](audit100.json) · [Evaluation](metrics100.json)

The writer uses #99's checkpoint, including weak lexical cues, an assigned purpose and a sparse bidirectional word decoder. No sentence frames, human line edits, sample selection or new base language training. Each writer makes the usual line edits, then makes two passes over the same candidates. A new reader predicts audience, purpose within audience and nine event types from summed word and adjacent word-pair weights across all six lines. The writer scores each substitution against its own targets, with fluency, repetition, discretion and edit costs. Only the revised book circulates. The reader has no direct access to those targets at inference. It cannot identify a particular recipient, resolve pronouns or check whether a line makes sense.

Two independently fitted readers use disjoint sets of 32 native seeds each, two histories per seed, four writers at each of years 20, 45, 70 and 95. Each sees 1,024 books, both drafts and line edits. Each checkpoint trains cumulatively through that year with a vocabulary built across its training split. Both use the same frozen writer and feature design. Seed 51064 is reserved for the performance. Seeds 51065–51068 supply 128 held-out books. The comparison uses identical candidate pools within each book. Earlier revised books change later drafts, so these differ from #99's standalone run.

The outside reader's balanced accuracy on pardon versus remembrance increased from 93.6% after line edits to 95.3% after whole-book revision. Warning versus shelter stayed at 100%. Event macro F1 rose from .648 to .695. Excluding explicit cue and event tokens plus touching pairs at inference reduced final event F1 to .546. These small, related samples measure recovery of simulation labels. They cannot establish literary quality. Reversing the audience also changes purpose. Removing hidden deed information and later events reproduced all books.

## Replay

From experiments/reader at the freeze, Python 3.12 with NumPy 2.3.5 on Linux. Extract ZERO-Internal-Reader.zip into /tmp/zero100. Use a fresh destination for refitting.

```sh
d=/tmp/zero100
(cd "$d" && sha256sum -c freeze.sha256)
python -B -m unittest
python -B perform100.py "$d" | cmp - first100.txt
python -B audit100.py "$d" "$d" | cmp - audit100.json
python -B measure.py "$d" "$d/primary" | cmp - metrics100.json
python -B edition100.py "$d/books100.json" /tmp/edition.html
python -B samples.py "$d/primary" "$d" /tmp/refit100
python -B internal.py /tmp/refit100
```

Literary sources in corpus/README.md. [Universal Dependencies English Web Treebank v2.18](https://github.com/UniversalDependencies/UD_English-EWT/tree/491be069d36e378f67c29f183699eea88308ea42) annotations © 2013–2021 The Board of Trustees of the Leland Stanford Junior University. Adapted counts under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
