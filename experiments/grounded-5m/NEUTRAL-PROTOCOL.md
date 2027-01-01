# Corrective neutral-reference pilot (fixed before execution)

The previous frozen run missed the paired advancement gate and its 16/16 hidden
success collapsed to 0/16 after uniform renaming. Independent decoy ordering
changed 12/48 predictions. We retain that evidence and do not choose its
weights. This final bounded local pilot starts again from the original
5,049,600-parameter released checkpoint and tokenizer.

- Exact same CPU FP32, 2 threads, 96 updates per tuned arm, seed 31,
  learning rate 0.00003, 8 worlds per family, 32 generated tokens.
- Same contrastive candidate-ranking/continuation loss, Dickens replay and
  frozen-parent KL anchor, same Hawthorne and Alcott retention windows.
- Fresh disjoint world namespaces and entirely new train/dev/test/confirm
  institutions and observer names. Uniform neutral references, no branch,
  target, family-specific reference prefixes or ordinal event tags in prompts.
- Four receipt lines in every view. Match reference multiplicity pattern
  [2,2] or [2,1,1] across each observed/partial pair. The target's repeated
  appearance is relevant causal evidence, but mere counts of repeated
  references or a special string prefix cannot reveal the answer. Balance
  unknown cases: half target entirely absent, quarter only receipt, quarter
  only closure. All partial views compatible with both full schedules.
- Training sees original and one legal adjacent independent-event permutation
  of every world. Matched shuffled control gets identical samples, budgets
  and candidate computation, changing only the observed pair truth mapping.
- Fresh confirmation contains 16 worlds, neither original view nor its legal
  independent permutation used for training. Gate on both views separately:
  at least 12/16 pairs correct, 15/16 unknown and 4-pair advantage over
  shuffled; at most 4/48 changed predictions across paired permutations.
  Retention remains +0.010 bits/byte maximum against frozen base for each
  held-out literary book. All conditions required, no selective promotion.
- Single exploratory seed and synthetic rule, even passing is not validation
  of free-form narrative or general reasoning. Report every result, exact
  raw output, complete dataset and source hashes; no further tuning against
  these confirmation families.

```sh
python experiments/grounded-5m/neutral_train.py --anchors /path/to/pinned/raw \\
  --output /tmp/zero-neutral96 --objective contrastive --steps 96 \\
  --threads 2 --worlds 8 --lr 0.00003 --seed 31 --sample-tokens 32
```
