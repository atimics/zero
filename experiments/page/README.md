# The second place

Choose **A page** in [the Living Library](https://atimics.github.io/zero/). Generation IV, Mera, a visitor, keepsakes 1 reproduce the [two first pages](first108.json). Expand either date under the prose to inspect the simulated breakfast. All inference runs on the device. The offline cache includes the prose model.

The [protocol](PROTOCOL.md) preceded development. [Freeze 78b4181](https://github.com/atimics/zero/commit/78b4181645ba3dc0ead36759cf989cc45f528ff4) preceded both readings. Neither page was edited. Both revisit March of year 88 from March of year 95. The shared history supports Maud's absence that morning. It says nothing about a permanent loss.

## What was learned

The Secret Garden, Anne of Green Gables, Great Expectations and Treasure Island supplied 6,062 filtered paragraphs with 12,672 sentences. Training counts paragraph sizes, consecutive sentence length bins, opening categories and clause joins. A bounded beam scores sentence boundaries, optional coordination and phrase placement using those distributions. The existing local realizer scores role order. The previous memory model ranks details across four generations. This release fits prose statistics once, shared across lives.

## What was designed

A scoring rule picks one missed breakfast, then an earlier shared meal with that guest. Without a missed breakfast the writer abstains. A seeded simulation expands these dates with furniture, food handling, sounds and traces. These are plausible inventions, not independent historical evidence. The developer supplied scene phases, salience weights, lexical choices, semantic relations and grammar constraints. No stored page, sentence templates or retrieval of novel passages. Some short facts admit very few wordings. The listener changes pronouns when addressing the absent person.

## Reproduce

Run from the repository root with Node 22. For optional refitting, place the four GITenberg text blobs in a directory as 113.txt, 45.txt, 1400.txt and 120.txt. The trainer verifies the Git blob IDs before fitting.

```sh
python experiments/page/train.py /path/to/texts | cmp - docs/prose.json
sha256sum -c experiments/page/freeze.sha256
node experiments/page/first.mjs | cmp - experiments/page/first108.json
node experiments/page/measure.mjs
```

For seed 1 all 32 records produced pages of 212–261 words. All 32 abstained after removal of missed breakfasts. Of 364 distinct sentence strings, 222 occurred on multiple pages. The most common appeared on 24 pages. These are descriptive checks on related lives, including development examples. Repetition remains substantial. No human preference test was run.
