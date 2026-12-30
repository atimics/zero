# ZERO · Learned Expression

[Freeze before performance](https://github.com/atimics/zero/commit/adef97521abf69e6a26c7d2de94359633ff606af) · [Unedited first run](first102.txt) · [Tests](metrics102.json) · [Phrase reuse](transfer.json)

The writer retains #101's private ledger, planned events, pressure rule, six-line limit and historical audience assignments. No hand-authored sentence frames. The literary grammar learns pause locations, punctuation, argument sites and short phrases from Shakespeare, Blake and Crowley. The global corpus is available to the model. Actual reading records influence choices without restricting every phrase to the books the character has read.

This is constrained recombination. Each line carries one planned event. The decoder binds pronouns and participants, scores meter, reading familiarity, topic association and redundancy, then revises automatically. The old writer's 1,024 inner training manuscripts teach lexical associations including verb choices and prepositions, so earlier human vocabulary decisions still influence the work. Short literary fragments can recur verbatim. A five-word overlap filter applies within each line. The edition lists the layout reference followed by phrase references in generation order. References identify source lines, not exact quotations.

Two separate training populations use native offsets 0–31 and 32–63. Both share the same initial language resources. Four cumulative rounds per population each add 256 manuscripts from 16 simulated centuries with writers at years 20, 45, 70 and 95. Volumes circulate during simulation. The learned changes are sparse event-word counts and contrastive reader weights. No dense network was retrained.

## Findings

128 held-out books from four paired native seeds. The outside reader ranks aligned histories given the speaker and one line per event. Final strict wins were 110 of 112 four-way tests, compared with 111 drafts and 109 archived #101 results under this same evaluator. Masking strong lexical associations and teacher verbs reduced wins to 70. All 128 order trials failed on reversed memories. These are tests of alignment, not literary quality.

735 of 762 final lines were unseen among the new training drafts, revisions and counterexamples. Ignoring punctuation, case and participant names leaves 639. In the featured four books those counts are 21 and 13 out of 24. Phrases can be striking yet unsupported. For example, Corin's new action toward Etta misstates a reconciliation. A timeline win can come from explicit estate wording alone. Removing future records and sealed facts reproduced both bookshelves.

An import collision interrupted the held-out scorer after the books were saved. The fix imports the contrastive alternatives explicitly and scores that saved batch. No change to generation, checkpoints or first performance.

## Replay

Use the PR's current code, Python 3.12 and NumPy 2.3.5. Extract ZERO-Learned-Expression.zip into /tmp/zero102. From experiments/expression run the following.

```sh
d=/tmp/zero102
(cd "$d" && sha256sum -c freeze.sha256)
python -B -m unittest
python -B perform102.py "$d" "$d/primary" "$d" first | cmp - first102.txt
python -B perform102.py "$d" "$d/primary" "$d" test
cmp metrics102.json "$d/metrics102.json"
python -B transfer.py "$d" "$d"
cmp transfer.json "$d/transfer.json"
python -B edition102.py "$d/books102.json" /tmp/edition.html
python -B diction.py "$d" /tmp/refit102
python -B poet102.py "$d" "$d/primary" /tmp/refit102
```

Literary sources in corpus/README.md. [Universal Dependencies English Web Treebank v2.18](https://github.com/UniversalDependencies/UD_English-EWT/tree/491be069d36e378f67c29f183699eea88308ea42) annotations © 2013–2021 The Board of Trustees of the Leland Stanford Junior University. Adapted counts under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
