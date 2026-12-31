# ZERO 107 · A memory of mornings

[Open the library](https://atimics.github.io/zero/) · [Frozen bundle](https://github.com/atimics/zero/commit/9a66b33a5298c10801d360ab217c7e40f6d9bc63) · [First six conversations](first107.json) · [Training](metrics.json) · [Behavior](results.json)

Select the cup. The calendar shows one breakfast per month for twenty years. Green marks a shared table. Rust marks an extra place set for someone absent. Use the slider to inspect a morning. A dated disclosure under a response opens the morning that contributed its detail. Browsing the calendar does not change the chat. Wait for Offline library ready before disconnecting. Reload once if an older release is cached.

## What is simulated

These mornings are fictional additions. The browser reconstructs 240 samples before the speaker answers. Random draws depend on household seed, character or pair, date and physical process. The same draw is reused across histories. A shared object alone cannot establish attendance. Love or marriage allows a visit, separation interrupts it and reconciliation permits it again. The simulation uses the speaker's history. Two characters can have different records. Each household keeps its 104 meal inventory throughout the period.

Repeated visits create an expectation of company. That expectation decays after separation. When an expected companion is absent the character can set a second place, wait longer and encounter cold food. A cooling equation estimates temperature from delay, ambient temperature and dish. Contact with a chipped rim increases later avoidance. Arousal and accumulated disappointment influence subsequent mornings. These states, the physical constants, emotion labels, inventory and sensory vocabulary are designed. They are neither observed human behavior nor evidence of consciousness.

## What is learned

Four logistic models estimate whether the same cue will recur six months later. Each sees only information through the sample date. This is a proxy for how durable a cue is, not a direct measure of autobiographical recall. Selection combines predicted recurrence with novelty, absence, distress, listener and recency. The 104 decoder orders words from semantic facts. No new sentence frames or stored dialogue. The earlier 105 duration model and 106 listener rules remain in use.

The first three generations contributed 184,320 mornings across both histories and household seeds 1–32. We sample targets every third month after a year of context. Testing used 30,720 mornings in year-95 records with seeds 33–48. Households vary the same archive, not 896 independent biographies. The six-month prediction beats the channel-specific constant training rate for all four cues in held-out Brier score. Touch improves least.

Across 128 held-out speaker and seed combinations, 112 volunteered a sensory observation. Replacing trained coefficients with zero changed the recalled date or channel in 64 cases, the actual words in only 14. All 128 seat answers corresponded to a shared breakfast, rim follow-ups stayed on that date and temperature answers identified the actual dish. These checks test grounding, not literary merit. Different memories often compress into the same words. The direct food and texture questions can switch back to the current meal.

## Replay

From the repository root using Node 24, with Playwright and Chrome for the browser check

```sh
node experiments/interior/train.mjs | cmp - experiments/interior/metrics.json
sha256sum -c experiments/interior/freeze.sha256
node experiments/interior/first.mjs | cmp - experiments/interior/first107.json
node experiments/interior/measure.mjs | cmp - experiments/interior/results.json
node --test experiments/library/site.test.mjs
python3 experiments/library/check.py
```
