# Bounded contrastive follow-up (fixed before execution)

The first 32-update screen did not establish causal-order intelligence. It taught
the expected output labels and abstention, but only one of eight fully observed
held-out pairs was answered correctly on both counterfactuals. This motivates a
contrastive target rather than simply more of the same label prediction.

We fix the following follow-up settings before examining its results:

- CPU FP32, 2 threads, 96 updates per tuned arm, seed 31, learning rate 0.00003,
  8 worlds per family, 32 raw generation tokens, existing 5,049,600 parameters.
- Exact released 5m-1024 checkpoint and tokenizer, unchanged. Base is frozen.
- Grounded vs shuffled: identical example order, all three candidate target
  computations for each of three prompts per world (two ordered observations,
  one partial observation), matched anchor recurrence and optimizer settings.
  Shuffled control uses seeded permutation within each observed pair. Match
  hidden and observed receipt-line counts at three: a partially informed view
  contains zero or one relevant receipts and authentic unrelated decoys. Both
  legal schedules give this observer the identical partial observation.
- Training objective = 0.10 candidate CE + 0.20 candidate-ranking CE +
  0.50 original-prose CE + 0.20 KL divergence to the frozen parent on prose.
  Ranking considers every candidate's summed sequence loss. Both observed
  labels use three BPE tokens; unknown uses four. These are diagnostic tags;
  no authored literary sentence completions enter the supervision.
- Frozen source lock: Dickens (98) replay only; Hawthorne (77) and Alcott (163)
  scored separately on identical fixed eight windows of 64 targets. These are
  not the full Gutenberg release evaluation.
- The first study's validation and test families are now development
  diagnostics. New confirm families watchtower/Roan and bakery/Una are absent
  from all first-run records and all training. Entire world/author/family
  provenance is distinct; 16 paired worlds in the new confirm split.
- **Provisional advancement gate** on all 16 confirm pairs: at least 12/16
  pairs both correct (75%), at least 15/16 hidden controls unknown, and at
  least four more pairs correct than the matched shuffled arm. Literature
  retention: held-out Hawthorne and Alcott each worsen by no more than
  0.010 bits/byte relative to frozen base. All conditions must hold.
- One exploratory adaptation seed, synthetic shared rule in all families:
  even a pass supports a scoped diagnostic only, not genuine narrative
  reasoning, creativity, long-history transfer, or production readiness.
- Save every sampled token ID, raw decoding, model/source hash, input,
  continuation and candidate likelihood. Separate two raw free-form notebook
  continuations as illustrations only; no authored completion, editing,
  reroll, human selection, or factual accuracy claim. A no-go is retained.

Run:
```sh
python scripts/grounded_5m.py --anchors /path/to/pinned/raw \\
  --output /tmp/zero-contrastive --objective contrastive --steps 96 \\
  --threads 2 --worlds 8 --lr 0.00003 --seed 31 --sample-tokens 32
```
