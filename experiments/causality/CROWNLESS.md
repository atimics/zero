# Crownless hearing adapter

The Crownless research branch exports the canonical hearing projection for
analysts and a distinct actor-visible `crownless.causal.observation.v1` packet
after its host replays and validates that projection. ZERO accepts **only the actor
packet**, never the complete hearing journal. This adapter validates the narrow
Iona hearing shape and preserves separate provenance; it does not authenticate
arbitrary JSON or reconstruct the physical world. Only feed host-produced,
canonical replay packets.

```sh
node experiments/causality/crownless_adapter.mjs < actor-observation.json
node --test experiments/library/crownless-causality.test.mjs
```

An exact fixture exported by [Crownless PR 178 at
e8d10b0](https://github.com/atimics/crownless2/blob/e8d10b0885b52839f68058e54baa2ff787cb7aa4/tests/fixtures/causal-observations.json)
is copied byte-for-byte into [fixtures/crownless-observations.json](fixtures/crownless-observations.json).
It is deliberately synthetic research data, not a player incident. The Git blob
SHA is `026a958545c96bfb70c61b413b23b6a9a1ee3580`.

For paired actor packets, an array of packets is also accepted. Output
`zero.crownless-account/v1` has `prompt`, `modelInput`, `inputHash`,
`samplingSeed` (decimal integer string) and `provenance`. Pass only the prompt
to the local ZERO sampler; convert samplingSeed to an integer. The shared
Crownless generationKey yields the same sample RNG across branches.
Campaign identity, receipt IDs, branch IDs, and the factual source ID are
metadata and never enter the prompt. The allegation is explicitly unverified;
the official ledger is represented only when actually received at the hearing,
not as direct eyewitness testimony and not as a free-form accusation.
The legal ruling is an actor observation, not a model's recommendation.

This is a serialization contract and offline test, not a live Crownless
integration or an authority to write back model-generated prose.

## Frozen 5M diagnostic

With the same Python dependencies as [ZERO 115](README.md), run the exact
two actor fixture packets locally through the released 5M checkpoint:

```sh
python experiments/causality/generate_hearing.py > /tmp/hearing.jsonl
python experiments/causality/generate_hearing.py --audit /tmp/hearing.jsonl
```

The [unedited samples](hearing-first.jsonl) preserve both actor prompts and
exact generated token IDs. The [audit](hearing-verified.json) verifies the
stored trace without inference; the Node fixture test also binds it to the
actual adapter. Both use the same branch-independent sample seed, 128 tokens,
and fixed sampling settings. The generation does not retrieve additional
facts or use any prose templates, rerolls, ranking, rewriting, or fallback.

The original [8400dbe fixture generations](hearing-initial-8400dbe.jsonl) were preserved
when Crownless hardened its source identity metadata. Replaying against the
final exporter fixture yields [identical prompt and generated IDs](hearing-replay.json).
This is an exact reproducibility check, not a reroll or selection.

The prompts are 155 and 99 tokens. The model generates different text, but
neither sample is a reliable hearing account. This is offline evidence that
the actor packet reaches actual inference, not evidence of grounded reasoning
or a production integration. NEVER write the generated text into game facts.
