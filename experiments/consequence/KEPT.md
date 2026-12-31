# What we kept · ZERO 110

[Two lives](https://atimics.github.io/zero/index.html?reading=kept) · [Protocol](PROTOCOL110.md) · [First readings](first110.json) · [Frozen browser code](https://github.com/atimics/zero/commit/407879702d750ff8d59c720531cab6c90539c7b6)

Choose a person. Each column follows the possession with the highest estimated sensitivity to memory over twenty years. Trace the choices shows each month against a second run within the same timeline. Read blind shuffles the two existing texts without regenerating them. It is a reader exercise, not a blinded research study. The columns are initially labelled.

## What changes

Twelve possessions start with individual wear and affinity. The simulation prices repairs, charges a disputed household fees and varies demand by season. Sharing builds attachment. Absence can make an object painful to use. Storage shields it until retrieval. Sale, loss or transfer removes it. These are designed dynamics with paired random draws. Disabling memory clears object attachment, habit, avoidance and pain from the start while retaining physical state updates, historical events and the original breakfast calendar. The comparator estimates the combined effect of these mechanisms. A difference cannot be attributed to one memory.

Twenty depth-three boosted trees use ten numeric or boolean state fields to predict the fraction of the following twelve months with different actions. Object names, speaker identity, year and timeline are excluded. Missing on one side counts as different. Training sampled every third month of seeds 2–7. Evaluation sampled every twelfth month of 8–9. Only complete windows enter these metrics. Among 1,216 annual choices, the selected object averaged 3.60 changed months versus 3.09 for attachment and 1.73 for uniform choice. See [metrics](metrics.json). This evaluates annual ranking, not retrospective maximum selection. The end of a life can be scored even when its future is unobserved.

The existing local language model orders roles and scores phrasing. Rules supply episode selection around the winning object, a potential second loss, sensory details, verbs and grammar. The writer has no stored sentences. The narrative compresses time and can repeat itself. Foreshortened dates, physical impressions and room details are simulated elaborations.

## Can a reader tell?

A separate bag-of-words reader learned from 120 texts using synthetic inheritance variants of ten other biographies. A paired comparison scores which text looks more like a disputed household. This reader never selected or revised the pages. It identified Mera's first pair. On 24 additional paired readings (Mera and Maud, seeds 10–21) it identified 23, including after removing food and temperature cues. This is a small, correlated test of two characters in a designed economy. A classifier can exploit repeated vocabulary. The result says nothing about human preference. [Details](reading.json)

From repository root, using Node 24, rerun the checks below. Mera's first pair uses generation IV, seed 1, visitor.

```sh
sha256sum -c experiments/consequence/freeze.sha256
node experiments/consequence/train.mjs | cmp - docs/impact.json
node experiments/consequence/first.mjs | cmp - experiments/consequence/first110.json
node experiments/consequence/reader.mjs | cmp - experiments/consequence/reading.json
node --test experiments/library/*.test.mjs
python3 experiments/library/check.py
```

The last command uses Google Chrome with Playwright in offline mode after caching.
