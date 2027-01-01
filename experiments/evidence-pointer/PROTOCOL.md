# Scoped pointer-copy pilot (fixed before execution)

The three preceding bounded grounding experiments (#116) were no-go on robust
causal order and abstention. Here the model selects **exact evidence addresses**,
not the answer to an authored prose rule. A trusted host persists source IDs,
witness grants and facts; ZERO receives a compact local typed view. The host
checks returned pointers and computes any temporal relation. Never let
generated prose or a model confidence score change world state.

## Fixed design

- Same exact released 5m-1024 subword weights and tokenizer:
  5,049,600 parameters, CPU FP32 2 threads. One 128-update aligned arm and
  one equally budgeted shuffled control, initial seed 47, learning rate
  0.00003. No new parameters or paid compute. The frozen base is also scored.
- Model context contains a typed query `Q REF role1 role2`, 4 visible
  `slot ref role trusted` rows in local arrival order, and a `P` completion
  boundary. Per-view randomly assigned compact addresses A–D and ref aliases
  M–P; assignment is seeded from stable world/event identities independently
  of the target, type labels and event order. No global ID/branch/campaign
  label in model text. Actor-visible untrusted reports can appear with
  trust n; ungranted private source contents never enter the view.
- The target is exactly two addresses in role order, or reserved X X for a
  missing/ambiguous/unverified/unauthorized pair. Every one of 12 ordered
  distinct address candidates plus X X is scored, without verifier filtering.
  All candidates encode to two address tokens. Prefix sharing computes exact
  two-token joint likelihoods, not a pointer oracle. The host revalidates
  sidecar and unique trusted witness-role membership before deriving
  before/after from the order. A model abstention releases no claim even if
  evidence exists; measure coverage as well as rejection.
- Every world supplies paired evidenced views with same supporting IDs and
  opposite temporal order; a partial/ambiguous view compatible with both
  histories. Match exactly four rows, reference multiplicities, role counts
  and trusted-row counts across the three views. Both evidenced and partial
  views include distractor untrusted reports. Eight case families balance
  absent, one relevant role, competing duplicate references, duplicated
  required role (ambiguous), wrong-source-scope and unverified evidence.
- Whole-world, family, observer and **ordered role-combination** splits:
  train r/c, t/h, k/g, s/d; validation k/d; development test t/g and r/d;
  untouched confirmation r/h and s/c. Individual role codes seen in train;
  held-out combinations are new query forms, not unseen physical laws.
  4 training families x 8 worlds =32, each includes original + legal
  independent-decoy permutation + uniform alias/address relabeling.
  A seeded shuffled 96-group schedule covers all before resampling.
  Validation/test/confirm have no training copies. Test original and both
  transformations of the same 16 fresh confirmation worlds separately.
- Shuffled control uses the very same model inputs, candidate computations,
  optimizer, literary replay and schedule; seeded random permuting of
  stable selected receipt IDs before re-encoding the same aliases disrupts
  the pointer supervision link on evidenced rows. Abstention labels remain
  correct in both arms; this compares evidence binding, not a no-learning
  control for abstention.
- Objective 0.15 exact pointer token CE + 0.25 unrestricted candidate
  ranking CE + 0.45 pinned Dickens next-token CE + 0.15 KL to frozen parent
  on pinned prose target positions. Score identical Hawthorne and Alcott
  windows separately (8 sampled windows each, 64 targets, not the complete
  original Gutenberg benchmark).
- **Fixed advancement gate** for original, permutation, and alias-relabeled
  confirmation separately: ≥12/16 pairs both exact; ≥15/16 partial cases
  abstain; ≥4 more fully correct pairs than shuffled; ≥24/32 evidenced
  cases verified, zero incorrectly verified pointers. For each transformed
  view, at most 4/48 changed predicted source ID sequences after resolving
  aliases (not equal token strings). Each held-out literary score must
  increase by no more than 0.010 bits/byte from base. All required. No
  candidate promotion in any case: this is a single-seed synthetic diagnostic.
- The exact host oracle is a deterministic baseline, not the neural result.
  Archive every candidate score, ordered source ID, raw free sampled pointer
  token trace and unedited prose *only after* a constrained model-selected
  pointer passes the verifier. Record suppressed prose on rejected/abstained
  cases; never reroll. These notebook continuations are examples, not a
  truth/quality evaluation. The constrained neural rank and independent
  unrestricted sample are separately recorded.

## Reproduce

Use the same frozen local raw Gutenberg editions 98/77/163 described in
`experiments/grounded-5m/README.md`; all hashes verified before training.

```sh
python -B -m unittest discover -s tests -p test_evidence_pointer.py
python scripts/evidence_pointer.py --anchors /path/to/pinned/raw \\
  --output /tmp/zero-pointer128 --steps 128 --worlds 8 --threads 2 --seed 47 --lr 0.00003
```
