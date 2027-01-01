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
8400dbe](https://github.com/atimics/crownless2/blob/8400dbe257b5825bdcb373b876a5e497a4bb61ed/tests/fixtures/causal-observations.json)
is copied byte-for-byte into [fixtures/crownless-observations.json](fixtures/crownless-observations.json).
It is deliberately synthetic research data, not a player incident. The Git blob
SHA is `22450b8375f10287c132d9971db6430be862e76a`.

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
