# Subwords and specialist predictions

Run `sh experiments/butterfly/subword-run.sh /tmp/zero-pieces` from the repository root.
Use a new output directory, Python 3.11+ with NumPy, a little-endian host and a C11 compiler.
The serial script repeats the pilot. The recorded fits ran concurrently within seed.

## Design

1. Split by complete play as in [the depth study](DEPTH.md). Learn 1,792 merge rules
   on training text. Each rule rewrites two older pieces as one piece. Restrict
   merges to lexical spans with optional leading space. All 256 bytes survive.
   The exact round trip is checked for every split before training. These are
   compression rules, not a syntactic parse.
2. Use 128 channels, three independently weighted recurrent layers with varied
   offsets and an 11-bit tree. Adam updates the visited rows. Each of two passes
   uses 13,921 blocks of 128 targets, omitting 36 trailing pieces. The same
   4,849,028 target bytes per pass are presented in every condition.
3. In curriculum mode the first pass sorts blocks by mean training unigram
   surprisal plus uniform noise in [0,1), mixing nearby difficulties. Replay
   all blocks shuffled on pass two. Controls shuffle both passes.
4. In multiscale mode the bottom layer always updates. Half the middle layer
   updates only when the consumed piece begins with a non-ASCII-letter byte,
   a word-start proxy. Half the top layer updates only on a piece containing
   punctuation or a newline. Idle channels copy their memory and backpropagate
   through the identity. On training data these clocks tick about 64% and 21%
   of the time. The rest of the channels always update. State resets every
   128 pieces in evaluation.
5. Compute canonical encoded sequence loss per decoded target byte. The initial
   input piece is excluded. Score the complete remaining validation and test
   plays, 144,476 and 146,391 bytes. The Python sampler independently reads
   C weights. Its full neural scores must agree to within 0.000002 BPB.
   For generation, draw 96 pieces at temperature 0.8 over normalized piece
   probabilities. Seeds 12, 13 and 14 correspond to the three prompts.
   Each pair uses the same random draws. No samples are selected by a judge.

## What counts as an expert

We apply fixed multiplicative factors to the recurrent distribution, then
renormalize. There is no learned routing and no access to future tokens.
All specialist statistics are learned only on the training plays. They add
memory and computation beyond the 527,359 neural parameters. The neural cell
still uses sparse recurrence. Experimental Python scoring expands the tree
to all leaves and uses dense NumPy operations.

- **Spelling** tracks an ASCII-letter prefix and discounts illegal continuations
  by a factor of 0.02 where the training vocabulary provides evidence. It is
  a soft preference. Unknown forms remain possible.
- **Grammar** clusters the 2,048 pieces into 48 classes by neighbouring piece
  distributions. Two preceding classes predict the next class. A smoothed
  class likelihood ratio to the power 0.25 adjusts the prior. Classes are
  induced automatically. Some capture punctuation or morphology rather than
  part of speech.
- **Topic** uses smoothed passage co-occurrence of 753 frequent word-like
  pieces. Up to six recent cues in 64 pieces adjust candidate weights.
  Shared topics cannot establish who did what, resolve contradictions or
  track facts. The experiment does not establish semantic reasoning.

## Earlier work informing the design

- [ZERO.5](https://github.com/atimics/zero-grounded-literary-lm/blob/b0dfae07ad0ee78fa8bd326d8d7fd87e226c3f9e/EXPERIMENTS.md) reported a learned boundary router losing to BPE. [ZERO's prior model card](../../docs/subword/MODEL_CARD.md) gives the precedent for 2,048 symbols.
- [NSRL](https://github.com/atimics/nsrl/blob/6b1e55d2835b0bc8cc342fe8177de88b65e3107f/docs/literary-scale-up.md) found a learned router could lag a fixed specialist. [CRLP](https://github.com/atimics/crlplrimes/blob/d629fda25e68bb92c9130e56eb23b407b8eba5b6/docs/haiku_lm.md) used a prefix trie alongside separate coherence scoring.
- [SEQUITUR](https://arxiv.org/abs/cs/9709102) provides a grammar induction analogy. This implementation uses frequency-based byte pairs. [Hierarchical Multiscale RNNs](https://arxiv.org/abs/1609.01704) motivated copy paths. Here boundaries are deterministic.
- [Spell Once, Summon Anywhere](https://arxiv.org/abs/1804.08205) separates spelling from word modeling. [Winston and Kolter](https://proceedings.mlr.press/v306/winston26a.html) demonstrate the importance of evaluating syntactic and semantic abilities separately.

## Results

Full test play BPB means over seeds 301 and 302, lower is better.

| Mode | Schedule | Neural | + spelling | + grammar | + topic | All three |
|---|---|---:|---:|---:|---:|---:|
| 0 | Shuffle, all channels update | 2.22775 | 2.15620 | 2.22124 | 2.22608 | 2.15079 |
| 1 | Curriculum only | 2.23279 | — | — | — | — |
| 2 | Multiscale only | 2.26041 | — | — | — | — |
| 3 | Curriculum and multiscale | 2.26246 | 2.18181 | 2.25376 | 2.26075 | 2.17487 |

Each single-specialist column starts from the neural model alone. C and Python
scores matched within 0.000002 on all eight split/checkpoint pairs.
See [full results](piece-results) for all runs, learned classes and paired
continuations. Run `python3 verify-pieces.py piece-results` in this directory.
The neural baseline wins both seeds before expert reweighting. The topic
contribution is small. The test is one repeatedly examined play. This pilot
cannot isolate byte versus subword effects across the previous experiment,
which used fewer parameters, fewer bytes and a different effective context.
