# Rose addresses Willem

[First performance, both timelines and derivations](performance.json) · [Precommitted protocol](PROTOCOL.md) · [Audit](audit.json)

This is a sparse composition expert for ZERO. It reuses the semantic adapter from the earlier grammar experiment. No neural checkpoint update. The case, orientation of the voices and decoding algorithm were fixed before running. [Frozen decoder](https://github.com/atimics/zero/commit/eac8fb99a55efe0086ace6874363cde9978fa91d) selects the highest-scoring licensed realization deterministically. A second fit reproduced both outputs byte for byte.

The experiment uses all direct events between these two characters. Rose speaks in the first person. Hearth and River are names of religions. The letter carries a possibly mistaken belief. Discovery refers to what the sender actually did. Claims about the promise are nested under a belief or discovery predicate. The simulator records punishment as a retaliatory act. It does not say Rose killed Willem.

## Learned and specified components

* Hand-specified components include event meanings, argument binding, perspective, vocabulary alternatives, case and tense features, the optional comparison attachment, syllable preference, and punctuation. No ordered sentence strings are provided. Local order and most inflections are learned from dependency annotations.
* Literary counts, word associations and 332 short comparison fragments come from training lines in the Shakespeare and Blake split. The scorer balances local fluency, length and image association. Comparisons are borrowed fragments, not historical evidence. The five-word veto spans lines.
* A sparse logistic discriminator trains on 32,693 relevant events from scenarios 0–399 and single-field corruptions. Its inputs are explicit mismatch flags, not raw text. It learns to penalize disagreement. The separate exact equality check would also reject those candidates. Neither method can infer arbitrary English entailment.
* The inverse check indexes licensed surfaces for each fact and several competing meanings. It checks the core clause and separately verifies that imagery is from the allowed list. A misleading comparison can still pass. The intervention suite checks the decoded letter follows belief only, while discovery follows truth. Counts include repeated tests across timelines. The additional held-out structured tests operate on fields, not independently judged poetry.

## Reproduce with Python 3.12

From here, with meaning.gz extracted into /tmp/meaning, run the second command. For full retraining, supply the verse.jsonl from the Inheritance of Sorrow bundle, histories.jsonl from the Thousand Tragedies bundle, and the English Web Treebank revision below.

```sh
python3 train.py /tmp/ewt /tmp/verse.jsonl /tmp/festival/histories.jsonl /tmp/meaning
python3 engine.py /tmp/meaning
cmp performance.json /tmp/meaning/performance.json
python3 verify.py /tmp/meaning /tmp/festival/histories.jsonl
python3 -B -m unittest
```

[Universal Dependencies English Web Treebank v2.18](https://github.com/UniversalDependencies/UD_English-EWT/tree/491be069d36e378f67c29f183699eea88308ea42) annotations © 2013–2021 The Board of Trustees of the Leland Stanford Junior University. Adapted annotation counts and traces under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
