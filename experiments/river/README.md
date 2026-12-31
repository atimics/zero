# The River Archive · ZERO 112

[Read both editions](https://atimics.github.io/zero/index.html?reading=river) · [Protocol](PROTOCOL.md) · [Lost meadow](first112-0.json) · [Kept meadow](first112-1.json)

The Crown, Ember priests, Tide sisters and goblin readers have distinct allegiances, tastes and powers of circulation. A ban closes the public route. A smuggled copy can still reach a later generation. Inspect each book's events, reading history and evidence in the editions above.

Four generations produced 16 works per timeline per seed. Each policy trained on 1,024 books. Seeds 34–41 vary circumstances within the same biographies. They do not test transfer to new worlds.

| Held-out measure | Testimony | Popularity |
|---|---:|---:|
| True claims out of 3,472 | 3,392 | 2,794 |
| Witnessed truths at risk ≥ 0.6 | 1,455 | 681 |
| Of those, omissions that improve approval | 947 | 451 |
| Of those costly claims, omissions lifting a ban | 71 | 48 |
| Books banned out of 256 | 132 | 96 |
| Mean approval | 0.020 | 0.123 |
| Later accesses | 574 | 652 |

The testimony policy publishes more exposed facts. The share that costs approval once included is similar (65.1% versus 66.2%). Even tiny positive costs count. Under open publication the testimony policy receives 870 later accesses. See [matched comparisons](metrics.json).

Both policies learn marginal approval from removing one claim at a time with the audience fixed. Testimony adds an explicit reward for accuracy, witness and risk scaled by later access. The simulator supplies truth during training and scoring. The policy can see witness status, a strong proxy. These incentives are designed. They do not establish moral agency.

The simulator supplies English subjects, predicates and objects. ZERO selects claims, orders words with the existing grammar model and can embed reports with learned complement statistics. Short lines often follow directly from those fragments. There is no bank of finished sentence frames, external inference, manuscript reranking or human editing.

## Replay from repository root

Use the checked-in weights for exact replay. The browser test compares both complete archives before checking the offline reader.

~~~sh
sha256sum -c experiments/river/freeze.sha256
node experiments/river/first.mjs > /tmp/river.json
python experiments/library/check.py
~~~

To refit the policies and reproduce the comparison, run the following in a clean checkout. The optional complement fit uses the four cached novels described in experiments/page/train.py.

~~~sh
node experiments/river/train.mjs > /tmp/testimony.json
cmp /tmp/testimony.json docs/testimony.json
node experiments/river/evaluate.mjs > /tmp/metrics.json
cmp /tmp/metrics.json experiments/river/metrics.json
~~~
