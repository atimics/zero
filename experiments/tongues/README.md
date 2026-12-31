# Tongues of the river

Fit reading statistics on a wider library. Pass books between generations. Learn local senses from simulated encounters. Test a translator on each new generation before exposing it to the answers. Compare a pooled reader with a reader tracking the speaker. Evaluate all available terms in both histories for seeds 2 through 129. Freeze before opening the paired first editions on seed 1. Retain every voice, mistake and abstention. Never rerank manuscripts.

Seeds 2–29 were seen during implementation. Report 2–129 as development results and repeat on untouched seeds 1000–1127. Both predictors see the same partial family notes before the current generation. The opening generation has no glosses. All later guesses count.

[Read the manuscripts](https://atimics.github.io/zero/index.html?reading=tongues) · [All first editions](first114.json) · [Training texts and blob hashes](sources.json) · [Scores](scores.json)

## A travelling library

17 works furnish 1,185,554 alphabetic tokens, including verse, dialogue and headings. The original four supply 448,884 by the same method. The browser receives counts. Each volume has one keeper. A community picks an available book based on vocabulary overlap, variation and prior use. Book frequencies influence which incidents it records. Sentence and conjunction statistics shape the telling. The final line draws a predicate from the book, favouring occurrences near the shared symbol. Each book read travels with its marginal note at the end of the generation. Its recipient can take the manuscript into account at the next writing.

## Translation

Each local lexicon associates six concrete words with a closed set of possible meanings derived from authored event features. Event proximity, inherited associations and contact affect usage. The family reader learns from a partial set of earlier notes, with a pooled prior. The control uses the same notes without speaker labels. This is a separate experiment from literary style. Reading another novel does not change a correct answer. The notes are simulated, not human judgements. A correct guess means exact agreement with the simulated interpretation.

Across 18,432 held-out guesses the family reader got 9,530 right (51.7%). The pooled control got 5,809 (31.5%). 6,907 senses changed between generations. 723 choices shifted under borrowing. Seeds vary circumstances in the same fictional world. These counts do not measure English proficiency. No external model participates. The authors supply event roles, metaphor vocabulary and constraints. The system composes the final lines from those ingredients.

A missing prior in the earlier beam search made some scores NaN. Under stable sorting, field names influenced the result. The default is now zero. Replaying the first editions from 112 and 113 reproduces their archives exactly. Use their historical commits for historical file hashes.

## Crownless 2 boundary

The prototype in docs/courier.mjs targets the browser viewer getters in src/wasm_api.c. It reads the last recorded burn for each live group, subject to a host witness check at the event tick. It cannot infer casualties, complete history or what a traveller knew. A durable integration should capture the event at creation before the ring wraps, persist campaign-scoped IDs, witness grants and custody in the game save, then expose only the reader's records. Never parse prose back into world mutations. The test uses mock exports. No game binary is linked.

## Reproduce

Obtain the exact Git blobs in sources.json under their numeric IDs with a .txt extension. Preserve their bytes. The browser, replay and evaluation need only the committed statistics.

~~~sh
python3 experiments/tongues/fit.py /path/to/texts | cmp - docs/readings.json
sha256sum -c experiments/tongues/freeze.sha256
node experiments/tongues/measure.mjs | cmp - experiments/tongues/scores.json
node experiments/tongues/first.mjs | cmp - experiments/tongues/first114.json
node --test experiments/library/{courier,tongues}.test.mjs
~~~
