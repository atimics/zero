# ZERO · The Persistent Self

[Freeze](https://github.com/atimics/zero/commit/9fc5c753fa99f5634c93cbad1c3c5da0b28859aa) · [First run](first101.txt) · [Held-out tests](metrics.json) · [Timeline comparison](actual.json)

Each person records directed episodes as they occur. Recipients update belief on disclosure. Only the revised book enters circulation. Only personally encountered nouns qualify for imagery from the literary trigram inventory. Public events may be shared, private reports are restricted. Inherited dispute and estate enter as categories. Sealed deeds do not. Counterfactual evaluation removes hidden information and future events and checks identical replay.

The planner prioritizes salient relationships, reversals, letters and estate conditions. It retains up to five events in time order plus an address. The author's intent follows #99's pressure rule. The sparse writer uses a supplied verb lexicon with argument requirements and optional modifiers. Dependency order comes from learned English Web Treebank productions in ZERO's existing checkpoint. Neither complete sentences nor ordered sentence frames are supplied. This tightly controlled generator often sounds like a ledger. It can introduce misleading similes. This experiment does not train the original neural model.

Two passive-aggressive rankers train on separate splits of 1,024 manuscripts each plus paired counterexamples across four generations per century. The internal model ranks candidate changes. The other evaluates surface lines against candidate plans given speaker identity and one aligned line per event. Both use the same generator. Training negatives perturb individual records, not entire causal simulations. Counts of nonzero or stored weights are not language model parameter counts.

## Interpretation

The 128 held-out books come from four native seeds in paired timelines. On 112 eligible books the outside reader preferred the actual plan over all three foils (direction, order, belief or estate). Both draft and final passed all 112. Masking supplied verbs and estate adjectives left 50 wins. Reversing memory lines produced 128 order losses. Empty text tied every trial. The reader changed 167 lines. 229 of 762 final lines were absent verbatim from both training splits including counterexamples. Five of 24 featured lines were absent by that measure.

The four featured books all beat their real alternate plan even without the final address. The first line explicitly discloses the inheritance category. Removing both endpoints leaves identical event plans for each pair. These are controlled alignment tests, not evidence of free-form comprehension. The old #100 baseline was never designed for alignment. Its first N-1 lines plus its last line are used for plans of N events. Its scores are diagnostic only.

## Replay

Use Python 3.12 with NumPy 2.3.5 and the repository at the freeze. From experiments/self, extract ZERO-Persistent-Self.zip into /tmp/zero101. test.json contains the archived #100 outputs.

```sh
d=/tmp/zero101
(cd "$d" && sha256sum -c freeze.sha256)
python -B -m unittest
python -B run.py "$d" "$d/primary" "$d" test
cmp "$d/metrics.json" metrics.json
python -B run.py "$d" "$d/primary" "$d" first | cmp - first101.txt
cmp "$d/actual.json" actual.json
python -B fit.py "$d" "$d/primary" /tmp/refit101
```

Literary sources in corpus/README.md. [Universal Dependencies English Web Treebank v2.18](https://github.com/UniversalDependencies/UD_English-EWT/tree/491be069d36e378f67c29f183699eea88308ea42) annotations © 2013–2021 The Board of Trustees of the Leland Stanford Junior University. Adapted counts under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
