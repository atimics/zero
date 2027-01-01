# Scoped evidence pointers · ZERO 5M

This is the follow-up to the [grounded transformer screens](../grounded-5m/README.md).
We keep the existing 5,049,600-parameter released subword model, teach compact
typed local **addresses** rather than arbitrary text claims, and place an exact
mechanical verifier ahead of prose. The model is never permitted to mutate
the world or authorize a fact.

## Result: no-go for neural pointer selection

The [frozen protocol](PROTOCOL.md) was committed at
`babdf05d8450af9224ef7686a282789527e19f6a` before scoring. Both 128-update
arms consumed exactly 76,160 logical input tokens and 26,368 candidate +
anchor target score evaluations; they used matched sequences and shapes,
a full first pass through all 96 original/augmented input groups, identical
initial weights/optimizer/anchors, and different aligned versus shuffled
source-ID pointer supervision. The shuffled control intentionally keeps
correct abstention labels and disrupts only evidence-address training.
No external paid inference or training used.

| Fresh held-out query combinations, 16 worlds | Frozen base | Shuffled | Pointer |
|---|---:|---:|---:|
| Original observed pointer correct | 4/32 | 0/32 | 0/32 |
| Original both schedules exact | 2/16 | 0/16 | 0/16 |
| Original partial/ambiguous abstain | 0/16 | 16/16 | 16/16 |
| Original verified source coverage | 4/32 | 0/32 | 0/32 |
| Permuted observed pointer correct | 3/32 | 0/32 | 0/32 |
| Permuted both schedules exact | 1/16 | 0/16 | 0/16 |
| Alias-renamed observed pointer correct | 2/32 | 0/32 | 0/32 |
| Alias-renamed both schedules exact | 1/16 | 0/16 | 0/16 |
| Changed resolved source IDs after legal reorder | 2/48 | 0/48 | 0/48 |
| Changed resolved source IDs after alias change | 48/48 | 0/48 | 0/48 |

Both tuned models assign highest unrestricted candidate score to ` X X`
on **every** original and transformed confirmation row. Hence the apparent
abstention and invariance wins are trivial: there is no verified evidenced
coverage or proof of reference selection. The exact host query, independent
of the neural ranks, gives the correct pair or abstention on all 48 rows of
each view. The source resolver rejects all invalid pointers and never
certifies a false source claim.

| Fixed literary-retention windows | Frozen base | Shuffled | Pointer |
|---|---:|---:|---:|
| Hawthorne bits/byte | 1.747652 | 1.752622 | 1.749910 |
| Alcott bits/byte | 1.580059 | 1.592836 | 1.590828 |

The pointer arm passes Hawthorne (+0.002257) but misses the Alcott +0.010
retention gate (+0.010769). This narrow eight-window score is not an
assessment of prose quality. The [entire fixed gate](pilot128/gate.json)
fails. Independent review reproduced all 432 primary/transformed candidate
choices and checked 351 individual candidate likelihoods with independent
model forwards (maximum float difference zero); all nine unfiltered sampled
pointer outputs were decoded from original token IDs. No rank in the sampled
three-row generation grid opens the prose gate, so no manuscript is fabricated
or selected to hide that failure.

A post-hoc forced non-abstention analysis is diagnostic only: even if X X
is artificially excluded, grounded original top pointer exactness is 2/32
versus 4/32 for frozen base and 2/32 shuffled. **Never override abstention
in gameplay or claim this is a safe alternative.**

## Actual Crownless transfer (one source pair, post-hoc)

The separate [typed resolver](https://github.com/atimics/zero/pull/120) at `ca38524edc24dbf04638be594131bb33124fe51a` has the pinned actual fixture exporting Iona's two
counterfactual gate hearings. Terminal ruling/evidence values and real source
IDs are not in the scored compact prompt. The 2- or 3-row fixture is marked
out-of-distribution, padded to four with unbound, ineligible dummy slots.
The exact host selection is ` C D` on the branch where Iona received the
reported theft allegation and verified archive ledger (6 deaths), and
` X X` on the branch where the ledger has not arrived. Report status means
the accusation was received, not that it is true.

| Actual packet | Host exact selection | Base model rank | Shuffled rank | Pointer rank |
|---|---|---|---|---|
| Ledger available | C D (resolved) | A B (rejected) | X X (miss) | X X (miss) |
| Ledger absent | X X (appropriate) | A C (rejected) | X X (appropriate) | X X (appropriate) |

All thirteen unfiltered candidate scores, raw two-token sampled outputs,
source packet/sidecar, and **actual JS resolver binding audit** are in the
archive. Every neural choice either rejects or abstains. Host exact selection
is the only fully correct 2/2 pair. No unverified claim is released. This is
one experiment fixture, not a generalization estimate.

## What should improve the actual model next?

Do not make the tiny LM solve a deterministic indexing problem before it can
write. The host already has precise witness-scoped receipt identities,
source trust, and event order; deterministic typed retrieval is both safer
and currently far more capable. Feed the verified local memory packet into
ZERO as a short conditioning prefix, keep exact facts and narrative text
separate, and let the model generate **unfiltered** literary continuations.

A distinct future model comparison could factorizedly predict one role's
address at a time (or use a supervised copy/read head under the same parameter
budget), but only if learned selection is needed for relevance rather than
exact lookups. Training 5M on genuine, larger governed literary corpora +
source-conditioned next-token prediction is more promising than repeated
label-only tuning. Preserve multi-author literary replay, compare several
training seeds, keep entire family and rule lineages held out, and score
actual raw manuscripts blindly. No authored story sentence frames or
selection of the best samples.

## Reproduce and inspect

[Protocol](PROTOCOL.md) · [Raw evidence zip](pilot128/evidence.zip) ·
[Per-file original SHA-256 manifest](pilot128/RAW-SHA256.json) ·
[Verified summary with case strata](pilot128/verified-summary.json).

The ZIP retains each exact pretty JSON byte stream with fixed entry ordering
and timestamp. The metadata and gate remain plain for quick inspection.
Separate experimental 20 MB checkpoints remain local and are reproducible;
released checkpoints and default runtime are untouched.

```sh
python -B -m unittest discover -s tests -p test_evidence_pointer.py
python -B experiments/evidence-pointer/verify.py experiments/evidence-pointer/pilot128
python scripts/evidence_pointer.py --anchors /path/to/pinned/raw --output /tmp/zero-pointer128 \\
  --steps 128 --worlds 8 --threads 2 --seed 47 --lr 0.00003

# After the separate evidence resolver supplies its pinned example JSON:
python experiments/evidence-pointer/score_hearing.py \\
  --example /path/to/first-example.json --trained /tmp/zero-pointer128 \\
  --output /tmp/external-hearing.json
```

The synthetic verifier operates on a host-constructed authoritative
packet, not cryptographic verification of arbitrary externally supplied JSON.
In the actual adapter transfer the independently pinned witness receipt
authority and resolver validate the request binding. All results are single
seed, bounded CPU diagnostic evidence and not a new model release.
