# The Asynchronous Library · ZERO 115

Two locally consistent histories may come apart because a book arrives before
or after a writer commits an edition. No hidden branch switch changes the
physical world. Start with the same River Archive history, identical writer
identities, testimony policy and environmental draws, and a fixed event graph.

The only scheduled difference is the delivery of Ansel's book to Alma relative
to her publication. If censorship or decay means there is no surviving copy,
there is no literary divergence from the race. A second control reverses two
independent publications.

See [the development protocol](PROTOCOL.md).

## What is new and what is not

The graph schedules explicit publication and custody events. The existing
`createPress` keeps its original writer index as an identity key. New receipt
IDs are typed stable author/year IDs, not scheduling ranks. Each publication
records its actually observed delivery IDs, a visible observation hash, a
separate full compositor-policy input hash, and its immutable output. Sorted
receipts yield a trace hash. The scheduler is an in-process research fixture,
not an importer for untrusted save files or a real Crownless production
scheduler.

This experiment restricts copy offers to earlier generations, a deliberate
difference from River Archive 112's sequential archive (which also offered
same-generation loans). It does not change any prior artifact or renderer.
The underlying physical chronology remains fixed; only the book network
branches. The simulator supplies event roles and facts. The River compositor
uses learned role ordering, not the 5M transformer.

The optional actual neural sampler uses the original 5,049,600-parameter
Gutenberg 5m-1024 model. The structured prompt includes only actor-known notes
and metadata/excerpts from actual route deliveries; a deterministic limit
preserves headroom for all 128 generated tokens. Every sampled token is traced.
A difference in text on different prompts is not evidence of understanding.
Of 16 paired writers, eight had changed input packets; six had different
actual prompts and generated sequences. The other two lost their input change
to the deterministic context budget. All eight unchanged inputs replayed the
identical prompt and token IDs. Raw neural text cannot mutate the world or replace its record.

## Run

From the repository root (Node 24, Python 3.12):

```sh
node --test experiments/library/causality.test.mjs
node experiments/causality/first.mjs > /tmp/zero115-first.json
node experiments/causality/evaluate.mjs > /tmp/zero115-evaluation.json
```

The model uses the published dependencies `torch==2.8.0`, `tokenizers==0.22.0`
and `numpy==2.3.5`. Run completely locally; no API or paid inference.

```sh
python experiments/causality/generate.py /tmp/zero115-first.json > /tmp/zero115-neural.jsonl
python experiments/causality/verify.py /tmp/zero115-first.json /tmp/zero115-neural.jsonl
```

The deterministic first receipt contains all 48 compositor works (32 race
works plus 16 independent-control works), all event receipts, and their source
traces. The separate neural panel contains all 32 first generations, including
failures. Compressed exact first artifacts: [receipt](first-receipt.json.gz),
[neural samples](first-neural.jsonl.gz), [token audit](verified.json) and
[128-seed evaluation](evaluation.json). Reconstruct offline with
`gzip -dc experiments/causality/first-receipt.json.gz > /tmp/zero115-saved.json`
and compare against first.mjs output. Verify the compressed JSONL directly:
`python experiments/causality/verify.py /tmp/zero115-saved.json experiments/causality/first-neural.jsonl.gz`. Use the explicitly labelled `--only-mera` diagnostic for two fixed
samples, not as a substitute for the full panel.

## Interpretation

The initial local run on seed 1 had a surviving forbidden Ansel→Alma copy.
Eight authors' observation packets changed, including Mera's; two compositor
texts changed (Alma and Maud). Mera's compositor text stayed identical despite
changed inputs. Across the fixed 128-seed follow-up, 61 offers survived and led
to changed observations, 12 changed at least one compositor text, no Mera
compositor text changed, and all 128 independent controls converged.

The actual 5M outputs are not grounded manuscripts: they freely introduce
foreign literary names, invented events and fragmented dialogue. This argues
for local witness/custody conditioning and held-out event selection before
larger model size or further recursive text training. We preserve the bad
samples rather than edit them into impressive literature.

## Crownless boundary

This is a read-only laboratory. For a durable game adapter, capture actual
events at creation, assign campaign-scoped stable IDs with branch membership
metadata kept outside model input, persist witness grants at the event tick and
custody in saves, and expose only the reader's observed records. Never infer a
complete history from the last-burn getter or parse generated prose into game
mutations.
