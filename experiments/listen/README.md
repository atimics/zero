# ZERO 106 · A listener in the room

[Open the library](https://atimics.github.io/zero/) · [Freeze](https://github.com/atimics/zero/commit/832826e0e3039afb954e17afe400c75bf2c8780b) · [All six conversations](first106.json) · [Results](results.txt)

Select a speaker, then choose Listening as. Visitor conversations keep the old local history. A hypothetical future child and each participant have separate threads. These are imagined conversations, including those with people no longer present. No messages leave the browser. If an older copy is cached, reload after the offline library is ready.

## What the listener changes

The existing 104 word generator and 105 omission and stopping models remain local. No dialogue frames were added. Topic matching now gives a direct request for a known event precedence over manuscript omission. Unprompted memories still compete for attention. Some answers end after a single event by design. Silence has no hidden event pointer. A chronological follow-up searches for the next unseen event in a later year involving the same person.

The new association table measures how strongly each object points to an event type compared with the background frequency. Training uses 4,160 shared traces from years 20, 45 and 70 across both branches and 32 household seeds. Seeds vary assignments within the same lives. The household simulator already ties marriages to cups and letters to correspondence. Learning this correlation is not independent historical discovery.

Audience preferences are designed. A future child gives extra weight to inheritance. A participant prioritizes shared traces and hears the second person. A visitor gets ordinary recall scores. These are role choices, not inferred identities. Verbs, grammar constraints, chronological rules and the candidate inventory limit expression. When a spoken event exactly matches a planned manuscript event, a separate disclosure control opens its corresponding original line. That line does not train or complete the chat turn.

## Comparison

The same 32 archive records produced 202 direct event prompts per version. Event IDs matched the requested topic in 147 cases under 105 and 202 under 106. Of the correctly answered turns with a later event about the same other person, 38 of 86 in 105 and 124 of 124 in 106 yielded a new later event on the next question. Denominators differ. These are integration checks on known data using event labels. They do not establish literary quality or general language understanding.

Changing the audience changed selected fact IDs or focus in 29 of 32 three-turn conversations. Removing learned object associations changed at least one listener’s sequence in 19 of 32 records. Mera's breakfast changes between histories but the two later replies remain the same for each listener.

## Reproduce

From the repository root use the 105 docs directory from commit 4a7e5c13becc1cb14151ff1c6bad18da2c848a08 for BASE. Node 24 runs the model checks. Playwright with Chrome runs the offline replay.

```sh
node experiments/listen/fit.mjs
sha256sum -c experiments/listen/freeze.sha256
node experiments/listen/first.mjs | cmp - experiments/listen/first106.json
node experiments/listen/measure.mjs "$BASE" | cmp - experiments/listen/results.txt
node --test experiments/library/site.test.mjs
python3 experiments/library/check.py
```
