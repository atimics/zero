# Causal evidence and the released ZERO 5M transformer

The purpose is to improve the existing **5,049,600-parameter** decoder without
pretending that a smaller tag-task loss is a better novelist. The unchanged
parent is the published `models/subword/5m-1024.pt` and frozen
`experiments/subword-scaling/tokenizer.json`. Prior context-length replication
found practical equivalence between the 256/1024-token arms; simply extending
context is not our first intervention.

## What this studies

The asynchronous-library simulation can deliver two genuinely different
histories to different writers. A transformer should distinguish what arrived
before a decision from what arrived after it, and abstain when the order is
unknown. This bounded synthetic screen tests that specific prerequisite. Its
targets are **diagnostic tags**, computed by a deterministic rule from actual
receipt order; no authored literary sentence targets or generated text are
treated as verified evidence. ZERO's existing structured literary compositor and
active Crownless model are unchanged.

We test a frozen base, a fine-tuned model, and an equally trained shuffled-pair
control. The training stream contains entire distinct world/observer/family
groups; simulated world IDs never enter the prompt. The control sees the same
inputs and balanced answer labels but randomly reverses labels within some
counterfactual pairs. Both tuned arms see identical prose replay windows.
No model output is rejected, re-ranked, edited, or fed back into the simulator.
The archived candidate ranking score is summed exact continuation token loss,
not a free-form response evaluation.

## Reproduce

Python 3.12, CPU Torch 2.8.0, tokenizers 0.22.0 and NumPy 2.3.5 were used in
the measured runs. No external inference or paid compute. Use a fresh output
directory. The frozen model and tokenizer are already in the repository.

Use the public-domain Gutenberg editions recorded in
`corpus/gutenberg/sources.lock.json`, named `98.txt`, `77.txt`, and
`163.txt` in one directory. Their raw and cleaned byte hashes are checked
before any training. Dickens is replay only; Hawthorne and Alcott are held-out
retention checks. The latter are eight fixed 64-target windows per book, not
the published whole-split benchmark. Raw editions are not added to this
experiment; use the pinned same-edition copies if the public server changes.

```sh
python -B -m unittest discover -s tests -p test_grounded_5m.py
python -B experiments/grounded-5m/verify.py experiments/grounded-5m/pilot32 experiments/grounded-5m/contrastive96

# Reproduce the original run at commit 91369ab159caea4f00d66d0bc9208826a0ca5bcb
python scripts/grounded_5m.py --anchors /path/to/raw --output /tmp/grounded-pilot32 \\
  --steps 32 --threads 2 --worlds 4 --seed 17 --sample-tokens 32

# Reproduce the frozen contrastive protocol
python scripts/grounded_5m.py --anchors /path/to/raw --output /tmp/grounded-contrastive96 \\
  --objective contrastive --steps 96 --threads 2 --worlds 8 --lr 0.00003 \\
  --seed 31 --sample-tokens 32
```

Every run saves input dataset and schedule, model/tokenizer/code/source hashes,
both candidate checkpoints in its local output directory, exact token IDs and raw
decodings, all per-example candidate scores, and literary-window aggregates.
The research PR preserves results and all input records, not the 20 MB
experimental checkpoint files. Released weights are never overwritten.
The verification script independently recomputes all archived arithmetic and
split identities without PyTorch. Exact retokenization and checkpoint replay
require the pinned runtime.

## Original 32-step screen: no-go

| Held-out test metric | Frozen base | Shuffled | Grounded |
|---|---:|---:|---:|
| Observed decisions | 8/16 | 8/16 | 9/16 |
| Both counterfactuals correct | 0/8 | 0/8 | 1/8 |
| Unknown (partial view) | 0/8 | 8/8 | 8/8 |
| Tag target nats/token | 3.779036 | 0.176641 | 0.175269 |
| Alcott bits/byte | 1.580059 | 1.590098 | 1.590555 |
| Hawthorne bits/byte | 1.747652 | 1.766424 | 1.766352 |

Both adaptations processed exactly 17,817 input tokens and 4,416 target
tokens. Diagnostic tag loss improved massively; relevant order sensitivity
did not. The hidden view in this first screen also has fewer receipt lines, so
unknown prediction has an easy shortcut. Raw continuations still repeat
or become incoherent. No candidate is promoted.

## Contrastive follow-up

See the pre-results [frozen protocol](CONTRASTIVE-PROTOCOL.md), committed
at 2f2bf75631ec87a51f1e3353476e7a69dd861643, for its exact target, control,
untouched confirmation families, and fixed advancement criteria. Both observed
candidate labels are three BPE tokens; unknown is four. This increases the
importance of considering exact paired correctness, not just absolute NLL.

Independent review found a further shortcut before the second run was complete:
all hidden rows have two `request-*` decoy references, and no observed rows
do, despite matched receipt counts. The frozen run is retained unmodified.
A neutral-reference and independent-decoy-order sensitivity screen assesses
this issue without retraining; it is post-hoc and cannot be called a
predeclared test. Do not treat a high original unknown score as proof of
evidence-bound abstention.

## Next model improvement

1. Use the durable Crownless receipt archive and ZERO 115 observation envelopes
   to generate **paired factual training tasks**, deriving gold from explicit
   receipts and independent validation, not a model-written manuscript.
2. Remove lexical shortcuts in the simulator and construct balanced
   counterfactuals with matched local views, unseen rules, entirely new world
   families and independent observers. Hold out complete generation lineages.
3. Preserve general literary recall with multi-author replay (and frozen
   parent distillation), rather than training exclusively on tiny rule tasks.
4. Keep checkpoint selection on validation only. Compare matched token and
   compute budgets over several independent training seeds, against a shuffled
   control, retrieval-only rule baseline, and frozen 5M.
5. Only then mix authentic public-domain literary continuations with verified
   observer-conditioned records; keep each branching culture's corpus private
   to that branch. Evaluate raw manuscript generation blind for factuality,
   coherence, leakage, repetition, and literary quality. No sentence frames,
   no rerolls, no automated quality claim from tag accuracy.

## Completed 96-step screen: directional improvement, no promotion

The fixed gate did not pass. Both trained arms processed 131,094 input tokens
and 15,168 candidate/anchor target tokens (including negative candidates).
Both had the same extra frozen-parent replay computation. The run retained
matched token budgets and no new model parameters.

| Fresh confirmation (16 paired worlds) | Frozen base | Shuffled | Grounded |
|---|---:|---:|---:|
| Observed decisions | 16/32 | 14/32 | 24/32 |
| Both counterfactuals correct | 0/16 | 0/16 | 8/16 |
| Unknown tags | 0/16 | 16/16 | 16/16 |
| Tag target nats/token | 3.837816 | 0.184950 | 0.243352 |

| Fixed retention window metric | Frozen base | Shuffled | Grounded |
|---|---:|---:|---:|
| Hawthorne bits/byte | 1.747652 | 1.757335 | 1.756617 |
| Alcott bits/byte | 1.580059 | 1.588818 | 1.587935 |

The grounded arm improved the paired-order diagnostic over matched control,
with 8 instead of 0 robust pairs. The fixed gate demanded at least 12.
Both literary-retention deltas (+0.008965 and +0.007877 bits/byte) satisfy
the narrow +0.010 gate. Neither the 16/16 unknown rate nor the lower tag
loss proves robust grounding, because the decoy naming shortcut is still
present. Raw free-form notebook samples are unedited and still often
incoherent. See the [exact loss curves](learning-curves.svg) and
[verified result summary](contrastive96/verified-summary.json).

An additional post-hoc transfer screen uses the other team's exact Crownless
hearing fixture, excludes terminal rulings and branch IDs from prompts, and
scores two different legal rulings (admit/embargo) as held-out candidate
continuations. No arm solves both. This is one out-of-domain pair, not an
estimate of generalization. [Raw outputs](contrastive96/hearing-transfer.json).

### Independent neutral-reference sensitivity (no retraining)

| Same confirmation families, same weights | Base paired | Shuffled paired | Grounded paired | Grounded unknown |
|---|---:|---:|---:|---:|
| Original | 0/16 | 0/16 | 8/16 | 16/16 |
| Opaque neutral references | 0/16 | 1/16 | 8/16 | 0/16 |
| Neutral + legal decoy interleaving | 0/16 | 1/16 | 11/16 | 0/16 |

Order sensitivity survives normalizing the reference prefix and persists
under a second legal ordering of independent distractors. Abstention
collapses for **every** arm in both neutral variants. This is a stronger
reason not to promote the model as a genuinely evidence-bound reasoner.
The sensitivity is not a new training seed or an untouched-world result.
[Independent script](neutral_sensitivity.py) and
[all scored rows](contrastive96/neutral-sensitivity.json).

Re-run using the local trained weights and original output directory:

```sh
python experiments/grounded-5m/neutral_sensitivity.py \\
  --repo . --pilot /tmp/grounded-contrastive96 --output /tmp/neutral-sensitivity.json
python experiments/grounded-5m/hearing_transfer.py \\
  --fixture experiments/grounded-5m/contrastive96/hearing-fixture.json \\
  --trained /tmp/grounded-contrastive96 --output /tmp/hearing-transfer.json
```

Changing only independent distractor positions changes the grounded model's
predicted class in 12/48 neutral rows (11/32 observed); shuffled changes 6/48.
The constant-prediction parent does not change. This is a causal-invariance
failure, distinct from simple accuracy. Future training must augment
independent-event permutations and score their invariance.

The Crownless team's subsequent fixture revision changed branch/event IDs only.
Re-running the actual [updated hearing fixture](contrastive96/hearing-fixture-updated.json)
gave byte-identical input strings, candidate scores, generated token IDs,
raw decoding and decisions for every arm. Both [runs](contrastive96/hearing-transfer-updated.json)
remain one source pair and every arm still fails to solve both.

The practical architecture recommendation for five million parameters is to
spend capacity on language and local evidence binding, not remembering a
world's entire physics. Store the full causal journal in the host. Give ZERO a
short, typed, witness-scoped view with stable local aliases and explicit
source/custody information. Train an evidence-pointer or reference-selection
task before prose completion; compare the existing Crownless structured
packet/slot/copy mechanisms with this text-only baseline under the same
parameter budget. Authority still comes from the deterministic validated
world, not from model-generated claims. No sentence templates are needed.

## Corrective neutral 96-step screen: no-go again, instability reduced

The [neutral protocol](NEUTRAL-PROTOCOL.md) was frozen at
06cd26fa8c6b30367bc2f1aa000fab8457c12feb before execution. It starts from
the same original checkpoint, not the previous tuned model. Every example
uses uniformly opaque reference IDs, four visible receipts, matched
reference multiplicity, and balanced absent/one-relevant unknown cases.
Each training world has two legal independent permutations. Of 32 possible
worlds sampled over 96 updates, 26 occur and 22 see both variants (23
original and 25 augmented pairs visited). Each tuned arm computes 150,291
input tokens and 15,168 candidate/anchor target tokens.

| Fresh neutral confirmation | Base | Shuffled | Grounded |
|---|---:|---:|---:|
| Original observed | 16/32 | 5/32 | 16/32 |
| Original both counterfactuals correct | 0/16 | 0/16 | 2/16 |
| Original unknown | 0/16 | 11/16 | 2/16 |
| Permuted observed | 16/32 | 5/32 | 18/32 |
| Permuted both correct | 0/16 | 0/16 | 4/16 |
| Permuted unknown | 0/16 | 11/16 | 2/16 |
| Predictions changed across variants | 0/48 | 0/48 | 4/48 |

| Fixed retention windows | Base | Shuffled | Grounded |
|---|---:|---:|---:|
| Hawthorne bits/byte | 1.747652 | 1.755622 | 1.756395 |
| Alcott bits/byte | 1.580059 | 1.589518 | 1.588986 |

Grounded matched the +0.010 prose-retention windows and four-change
invariance cap, but failed both paired-accuracy and abstention targets.
The four-change result is not evidence of robust accuracy, and the two
previous protocols were on other families/receipt forms. On primary hidden
views, grounded classified 1/8 absent, 1/4 only-receive and 0/4 only-close
correctly; under the alternate view these remain unchanged. Grouping all
48 rows by multiplicity, original grounded accuracy is 3/12 for [2,2] and
15/36 for [2,1,1], rather than strong reference binding. See
[verified summary](neutral96/verified-summary.json),
[fixed gate](neutral96/neutral-gate.json), [all raw scores and unedited
tokens](neutral96/results.json), [paired permutation scores](neutral96/neutral-robustness.json),
and [learning curves](learning-curves.svg).

This is an honest research no-go, not an improved production model. The
previous rank objective taught some order sensitivity but still exploited
reference markers. The final curriculum reduces scheduling sensitivity and
preserves sampled literary retention, not grounded reasoning. Do not
promote any candidate weights. The next distinct intervention is typed
reference binding and evidence pointers, not another pass over these
now-exposed test families.

```sh
python -B -m unittest discover -s tests -p 'test_*grounded_5m.py'
python -B experiments/grounded-5m/verify_neutral.py experiments/grounded-5m/neutral96
python -B experiments/grounded-5m/curves.py experiments/grounded-5m/pilot32 \\
  experiments/grounded-5m/contrastive96 experiments/grounded-5m/neutral96 \\
  | cmp - experiments/grounded-5m/learning-curves.svg
```

All runs use one local adaptation seed per objective. None constitutes
multi-seed evidence, a new literary language model benchmark, or a claim of
free-form generation quality.

Independent review also verified all 15 raw generated token decodings, model
and source identities, all hidden-compatible histories, all regenerated splits
and alternative orders. In the more competing-reference [2,2] stratum, grounded
gets 0/4 original pairs and 1/4 permuted pairs fully right; [2,1,1] gives
2/12 and 3/12 respectively. This is evidence against robust pointer binding.
