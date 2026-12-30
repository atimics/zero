# ZERO 104 · Conversation

[Try it](https://atimics.github.io/zero/) · [Freeze](https://github.com/atimics/zero/commit/2249ca0b309370ebb9d48d4777500a76196822bc) · [Both first turns](first104.json) · [Checks](metrics104.json)

Choose Mera Rillbank at year 95, seed 1, with an empty conversation. Click the breakfast suggestion. Switch timelines and repeat. Old conversations remain local. Clear the conversation first for an exact replay. Wait for “Offline library ready” before disconnecting.

## What learned

Four successive batches of 256 simulated records at years 20, 45, 70 and 95 update one shared statistical model. Each cohort also gets 10,394 new clauses sampled without replacement from six books. The first-person weighting favors conversational prose. Only 279 clauses matched a reader’s event label for an additional weight. The books supply most of the syntax. There is no claim of independent dialects.

The browser learns nothing from private chats. It loads frozen class transitions up to order four, relative token positions, verb preferences and event transitions. A beam of 44 hypotheses scores alternative word orders, lexical choices and optional function words. The planner supplies unordered facts. Singular determiners, preposition binding and coordination constrain the search. No stored reply text or authored sentence frames are used for Converse. The separate Compose and Classic modes are unchanged.

Topic routing, which kinds of facts to mention, the household simulation, conflict preference and candidate vocabulary remain designed. The #103 food inventory binds a poor estate to water with bread, a disputed estate above that threshold to milk with bread, otherwise oats with honey. No meal was observed in the historical archive. Maud’s relationship to Mera persists across these timelines. Their identical closing sentences expose the limits of variety.

## Evaluation

For 128 held-out records from seeds 65–68 the generator produced 98 distinct replies with just 11 distinct opening sentences. Both ingredient words were present in 128 cases. Changing estate conditions changed the expected food cue in all 128. Letter prompts produced different answers throughout. The simple subject-first coordinated meal check passed 128 times, falling to zero with word-order tables and lexical scores removed. The check is narrow. Coverage follows from constrained decoding. Neither measure establishes fluency or literary quality.

## Replay from the repository root

Use the [102 training directory](../expression/README.md) containing tomorrow.gz, inner-train.json and held102.json. For each entry in SOURCES in train.py use the GITenberg GitHub repository of that name and save the raw numbered text as NUMBER.txt in PROSE. The trainer verifies Git blob IDs before use. The works are Anne of Green Gables, Great Expectations, The Adventures of Sherlock Holmes, The Secret Garden, Treasure Island and The Adventures of Tom Sawyer. Only aggregate tables ship. The inherited English Web Treebank attribution and CC BY-SA terms in the 102 notes apply to adapted counts.

```sh
python3 -B experiments/say/train.py "$PROSE" "$ZERO102" docs
sha256sum -c experiments/say/freeze.sha256
node experiments/say/first.mjs | cmp - experiments/say/first104.json
node experiments/say/measure.mjs "$ZERO102/held102.json" | cmp - experiments/say/metrics104.json
node --test experiments/library/*.test.mjs
python3 experiments/library/check.py
```
