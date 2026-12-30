# ZERO 105 · Discretion

[Live library](https://atimics.github.io/zero/) · [Frozen browser build](https://github.com/atimics/zero/commit/fde1c781122068894dde425a6db0434f31b61ee5) · [First turns](first105.json) · [Training](training.json) · [Behavior](results.json)

Use Mera at year 95 with seed 1 in an empty chat. Try the breakfast suggestion in each timeline. After the first visit, wait for Offline library ready. Reload once if an older version is cached. The model runs entirely on the device. The library keeps prior exchanges locally. [Silence] is an interface label for an empty string.

## What changed

The word generator and food inventory come from [104](../say/README.md). In each of four cohorts, 256 records update two logistic classifiers. One predicts whether the writer included anything about a person in a five-year period. The other predicts inclusion of a specific event. The targets come from matching events against simulated manuscript plans. The classifiers see event attributes, recency, audience role and household conditions. They never see manuscript text, character names, timeline IDs or plans at inference.

The 1,024 records contain 7,283 events in 4,515 windows. Writers omitted 824 windows. Omission is a proxy. A capped manuscript can exclude something for lack of space. This can make speakers overly guarded. Earlier simulation choices shape what they value.

Each generation also contributes a separate quarter of 8,830 punctuated quotations from the six 104 novels. Two empirical curves estimate the fraction of passages still running after a given word count, split by whether the quotation opens with I. These are quotation spans, sometimes only part of a speech. At each sentence boundary the decoder combines conditional survival with the next fact’s relevance and a reproducible random draw.

Designed constraints include topic matching, vocabulary, a 0.5 disclosure threshold, the four-turn repetition window, recency discount and a link from an object to its partner before personal recollections. Food questions always receive a food fact. The decision to stop after that fact is variable. An unsupported question also yields silence. The old Compose and Classic modes are separate.

## Limits and controls

Held-out seeds 65–68 contain 128 records. Lower Brier scores are better. Window inclusion improved from 0.164 to 0.097 against a constant training prior. Event inclusion improved from 0.222 to 0.084. These measure agreement with simulated writers, not human judgments of taste.

42 breakfasts ended after one sentence, 45 after two. Disabling the length curves changed 41 reply lengths. There were 61 unique replies, down from 98 in 104. For 632 single-topic probes drawn from events present in the histories, 286 replies were empty, including all 28 mercy questions. Topic routing can match overlapping cues such as peace and war. These are behavioral counts, not a measure of intended concealment.

## Replay

Use the training inputs documented for [104](../say/README.md). From the repository root run

```sh
node experiments/dwell/train.mjs "$ZERO102" "$PROSE" | cmp - experiments/dwell/training.json
sha256sum -c experiments/dwell/freeze.sha256
node experiments/dwell/first.mjs | cmp - experiments/dwell/first105.json
node experiments/dwell/measure.mjs "$ZERO102/held102.json" | cmp - experiments/dwell/results.json
node --test experiments/library/*.test.mjs
python3 experiments/library/check.py
```
