# Evidence pointers · witness-scoped memory

ZERO can choose evidence, but it cannot create evidence. The model sees only
local typed slots; the host alone holds stable receipt IDs, custody, and
authorization. A selected pointer resolves to an actual field and its source.
In particular, `verified: true` in a resolver result means the **pointer**
was verified, not that the selected claim is physically true. The explicit
`evidenceStatus` distinguishes an official record, witnessed notice,
reported allegation, own action, or custody evidence.

**Default: deterministic host retrieval.** Neural pointer proposals remain an
optional diagnostic; the small-model pointer pilot did not establish selection
reliability. No model output changes which local records the host can retrieve.

This experiment is an offline, reusable Node contract built on ZERO 115 and
the exact [Crownless actor packet](../causality/CROWNLESS.md). It does not
deploy or update the live game or run another model.

## Model/authority boundary

1. A trusted host canonically replays its source and retains the authoritative
   fingerprints **independently of any model or untrusted actor packet**.
   `crownlessAuthority(raw,{trustedActorPacketHash})` checks the raw actor packet
   against that expected hash and adapts only the actor's received evidence.
   It does not accept an analyst hearing/journal. `literaryAuthority(run,workId,
   {trustedArchiveHash,trustedTraceHash,trustedOrderHash})` checks all three
   fingerprints and reconciles the actor's observation against its preceding
   actual delivery/publication receipts, route, copied text and claims. The
   ordered schedule hash is separate from the canonical sorted trace hash:
   independent event orders can have equal archives and traces, but a host
   must still bind the actual receipt sequence.
2. `packetize(authority,{aliasSeed,aliases,topicAliases,maxSlots,maxBytes,focus})`
   returns a public model `context` and a private provenance `sidecar` /
   `bindingHash`. Aliases are randomly permuted by a caller-supplied fixed
   seed, not a hidden outcome or campaign/branch identifier. Equal local
   evidence with the same alias seed produces equal model inputs. A changed
   packet can reuse an address for a different record, so the host always
   retains the binding with the inference call. Never give model code the
   sidecar, source hashes, branch identity or receipt identifiers.
3. `retrieveField(packet,query,bindingHash)` and
   `retrievePair(packet,query,bindingHash)` are the default deterministic
   memory retrieval APIs. The host materializes every uniquely available
   typed role, preserving agreeing corroboration in single-field proofs;
   unavailable or conflicting roles are explicit UNKNOWN/AMBIGUOUS. A pair
   can retain a known allegation while its ledger role is missing; it never
   fabricates a count or changes the evidence because a model abstains or
   guesses. Pass only the returned `narrative` object to a language renderer;
   keep its proof receipt IDs and original binding local.
4. `modelPairInput(packet,query,bindingHash)` is the complete model-side
   structured input. The query contains a neutral topic ref and exactly two
   ordered required roles (`kind`, `field`, admissible `statuses`). It does
   not contain target values. The optional compact renderer below matches the
   pointer pilot's serialized interface.
5. `resolvePair(packet,query,reply,bindingHash)` verifies exactly two ordered
   different local addresses, or explicit ` X X` abstention. Each role needs
   exactly one eligible receipt and both refer to the same neutral topic.
   Distinct agreeing receipts do not become arbitrarily interchangeable for
   paired evidence. No text output, extra explanation, partial answer, wrong
   role/status, mismatched binding, or unobserved address is accepted.
   The host materializes typed receipt values and source IDs and then may
   evaluate its own deterministic world rules. ZERO does not determine
   the actual hearing chronology or write resulting facts into the game.
   For async responses, `preparePair(packet,query,bindingHash)` returns a
   model-only input and a host request hash. The transport callback retains
   this original handle; `resolvePreparedPair(handle,{requestHash,reply})`
   rejects a mismatched request, even another query on the same context.
   The request hash is not part of the model prompt.
6. `resolvePointer(packet,{slot,field,value?},query,bindingHash)` is the
   single-field interface. An optional claimed value must equal the source
   with exact type and value. Agreeing corroboration may still answer a
   single-field query; conflicting reports are AMBIGUOUS rather than
   overwritten. `{slot:'UNKNOWN'}` is explicit abstention, appropriate only
   when the role is not uniquely available. `availability` and
   `pairAvailability` return source availability without revealing hidden
   values. An omission caused by packet budget is marked `truncated`, not
   treated as missing evidence or a negative finding.

An authority is an immutable in-process handle, and resolution binds to the
original packet object. Serialized copies are audit data, not authorization;
rebuild them from the trusted host after a restart. A malicious caller can
compute a SHA-256 for fabricated input, so hash matching alone is **not
authentication**. These checks preserve and enforce supplied host authority;
they do not attest the real world or cryptographically authenticate arbitrary
JSON. The demo pins exact earlier artifacts; a live system must integrate the
same boundary with its canonical event journal.

## Memory, retrieval, budget

Local firsthand notices remain witnessed; reports and manuscript claims remain
reported even if the upstream writer was a witness. Delivery verifies custody,
not the book's statements. The resolver retains rival versions of an incident
as separate records under a neutral shared topic, rejects duplicates and never
overwrites a prior claim. A received book includes an exact bounded text prefix,
not a generated synopsis. Only pre-publication copies with matching source
publication, delivery, route and content enter the writer's packet.

Select whole typed records using an explicit optional focus (`kind`, `field`,
`keywords`), then known-chronology recency and stable record key. The budget
limits local slot count and canonical UTF-8 bytes. It is not a model tokenizer
budget; a tokenizer-specific renderer must still check token cost. Omitted
metadata is never reassembled into model text. Evidence hidden by the budget
cannot resolve; if a matching source was omitted, abstain rather than silently
select from an incomplete set.

## Crownless compact pointer pilot

`renderCompactPair(packet,query,bindingHash,{padTo4:true})` accepts the
Crownless hearing domain with addresses A–D and neutral refs M/N/O/P. It
renders real rows in observed arrival order as the separate model pilot's
compact grammar (`Q P r c`, typed rows, `P`). Role `r` is the reported
allegation **as a report**, `c` is the verified official record, and `t` the
actor's own ruling. These are evidence kinds, not truths or model-written
facts. Eligibility is from known receipt status. Actual hearings contain two
or three rows; they are outside the four-real-row training distribution.
Optional padding supplies dummy noneligible `d n` rows on unused addresses;
they are never placed into the authority or sidecar.

The deterministic seed-7 fixture's ledger-first prompt has target ` C D`
(reported claim “theft”, official ledger count 6); the seal-first fixture
has no ledger and must abstain ` X X`. Different branch/campaign receipt
identities never enter the actual pointer prompt. The example selects answers
with a transparent host oracle to test the integration contract, **not**
with a trained model. Model quality is a separate experiment.

## Run

Node 24, from the repository root:

```sh
sha256sum -c experiments/evidence/freeze.sha256
node --test experiments/library/evidence.test.mjs
node experiments/evidence/retrieve.mjs | cmp - experiments/evidence/first-retrieval.json
node experiments/evidence/example.mjs | cmp - experiments/evidence/first-example.json
node experiments/evidence/verify-example.mjs ' C D' ' X X'
```

The [first example](first-example.json) preserves both real exported synthetic
actor packets as compact model inputs plus separate typed resolution receipts.
It also illustrates changed local report retrieval in Mera's ZERO 115
histories. Neither fixture is a player incident. Historic 111–115 artifacts
and actual raw model generations remain untouched.

The [default deterministic witness records](first-retrieval.json) are the
actual downstream format. Before the seal, the actor has a reported allegation
and official ledger count 6. After sealing before delivery, the allegation is
still known but the count is explicitly unknown. Provenance is a separate
proof array, not narrative input. For actual host-owned actor packets use:

```sh
node experiments/evidence/retrieve.mjs --trusted-actor-hash EXPECTED < actor.json
```

EXPECTED must come independently from the canonical replaying host. A hash
computed from the same untrusted packet is not authentication.

For external pointer studies only, `verify-example.mjs --stdin` accepts a
JSON array of `{id,before,after}` labels, reconstructs the exact pinned fixture,
and verifies both outputs with the original host-bound ordered roles. The
result is a diagnostic; it has no effect on default retrieval.
