# Sparse recurrent byte model

Run from the repository root with a portable C11 compiler. No downloads.

```sh
sh experiments/butterfly/check.sh
cc -std=c11 -O2 experiments/butterfly/bench.c -lm -o /tmp/zero-fly
for seed in 41 42 43; do
    /tmp/zero-fly corpus/shakespeare.txt 3000 "$seed"
done
for seed in 41 42 43; do
    for id in 3 0; do
        /tmp/zero-fly corpus/shakespeare.txt 15000 "$seed" "$id"
    done
done
```

## Pilot

Means over three seeds on the same final 4,096 next-byte predictions in
Shakespeare. Lower bits per byte (BPB) is better. See [raw output](pilot.txt).
GCC 14.2, Linux sandbox, portable scalar C, one process at a time.
Timings are illustrative wall times for training only.

| Model | Parameters | Updates | Test BPB | Mean seconds |
|---|---:|---:|---:|---:|
| ZERO transformer | 16,480 | 3,000 | 3.717 | 5.154 |
| No rotation | 16,671 | 3,000 | 3.796 | 0.434 |
| Selected butterfly | 16,751 | 3,000 | 3.665 | 0.470 |
| Fixed butterfly (3) | 16,751 | 15,000 | 3.257 | 2.611 |
| No rotation | 16,671 | 15,000 | 3.188 | 2.260 |

The selected row reports only the winning candidate's time. Training all
four candidates averaged 1.868 seconds per seed, excluding the control.
The search gets four tries against one baseline. Individual paired BPB
differences change sign. The longer follow-up uses five times as many
training bytes as the short run. ID 3 was chosen after seeing the first
pilot. The test slice was reused. Treat both comparisons as exploratory.
A clean replication needs fresh texts, equal tuning budgets, more seeds,
a tuned transformer backend and matched time or energy. The tree changes
output cost, so timing differences cannot be attributed to rotations.

## Computation

Each step starts with a byte lookup plus half the previous state.
Learned pair rotations mix channels at power-of-two strides.
A positive neighbour activates a multiplicative edge from its prior state.
Each channel then interpolates its old value with a tanh candidate using
a learned retention rate. The 32 floats of recurrent state occupy 128 bytes.
Training keeps a separate tape for backpropagation through 32 steps.
Only the rotation stages are invertible.

A binary tree predicts each successive bit conditional on the observed
higher bits. Eight length-32 dot products give the exact byte log probability
without a full vocabulary projection. This is teacher-forced scoring.
There is no sampler, checkpoint format or full-scale training integration.

The optional final CLI argument runs one model. -1 selects the production
transformer implementation at width 32, one layer, two heads, FF 64, RoPE.
0 skips rotation. IDs 1 and 2 use two stages, 3 and 4 use five.
Odd IDs start at stride 1, even IDs at 16. Without an ID the program
compares the baseline, control and four schedules. Selection among IDs
1–4 minimizes validation BPB plus 0.001 per stage, a heuristic cost proxy.
This searches schedules within a fixed family. It cannot invent operators.

Both implementations share ZERO's Adam optimizer (LR 0.003, clip 1,
zero decay), independent seeded window sampler and byte loader. Each update
uses one random 32-target training window with replacement. State resets
at each window. The final two disjoint 4,097-byte slices provide validation
then test, each scored in 128 contiguous blocks. The rest is training data.
The check script compares finite differences at the largest gradient in each
parameter group, checks fixed versus search validation and rejects bad inputs.

## Linux measurement

```sh
python3 experiments/butterfly/measure.py /tmp/zero-fly corpus/shakespeare.txt 3000 42 3
```

Optionally append `--energy /sys/class/powercap/intel-rapl:0/energy_uj`
on a quiet host with a readable package counter. Compare held-out BPB at a
fixed energy budget. Peak RSS includes the corpus. Package energy includes
startup, scoring and unrelated package activity. Sampling assumes less than
one counter wrap per interval. No energy counter was available for the pilot.

## Evolving sparse recurrence

From the repository root, build /tmp/zero-fly as above, then run

```sh
python3 experiments/butterfly/evolve.py /tmp/zero-fly corpus/shakespeare.txt /tmp/gen1.json --confirm corpus/crowley.txt
```

Add `--generations 2` to replay generation one and train the next population.
Use a new output path. The JSON is overwritten after each generation.
Python 3.10+ and the standard library suffice. The seed (default 17) governs
breeding. Models train from scratch using identical sampled windows within
each seed. No weights are inherited.

Each genome specifies neighbour stride (1–31 modulo 32), edge type (0 for
the positive-gated product, 1 for a weighted neighbour state), self feedback
in quarters (0–4), then an integer offset to initial retention logits
(−2 through 2). All 1,550 combinations have 16,671 trainable parameters,
32 recurrent floats and the same binary head. The founder [1,0,2,0] is
the original no-rotation model.

Generation one retains the founder plus 11 unique mutants. Subsequent
generations retain three elites, draw pairs uniformly with replacement,
cross genes independently and mutate one or two distinct genes to new
values. Duplicates within a population are rejected. Selection minimizes
mean validation BPB with lexicographic tie breaks. Timing is recorded
separately. This run measures short-window prediction. It does not select
for energy, speed or long-range recall.

### Generation one

[Raw rankings, parents, confirmation and proposed offspring](generation1.json)

| Phase | Founder | Winner [1,0,1,-2] | Paired wins |
|---|---:|---:|---:|
| Shakespeare validation, 2,000 updates | 4.00106 | 3.90346 | 3 of 3 |
| Crowley test, 4,000 updates | 3.46176 | 3.42476 | 5 of 5 |

Search used seeds 101–103 and never scored the Shakespeare test slice.
After selection, both architectures trained anew on Crowley with seeds
211–215. Each seed scores the same 4,096 held-out targets. These are five
training repetitions on one text, not five independent test sets.
The winner halves self feedback to 0.25 and shifts initial retention logits
down by two. Its learned retention may subsequently change. Connectivity
and parameter count stayed fixed. No speed claim follows from these timings.
Keep future selection on validation data and reserve a new text for the
next independent check. Generation two is proposed only.

## Generation two

[Search and confirmation](generation2.json) · [One-gene reversions](ablations2.json)

Build the current bench as above. From the repository root run

```sh
python3 -B experiments/butterfly/generation2.py /tmp/zero-fly /tmp/two.json
python3 -B experiments/butterfly/ablate2.py /tmp/zero-fly /tmp/reversions.json
```

The second command uses the committed generation-two winner. The original
evolve.py still reproduces the four-gene experiment. generation2.py reads
the saved elites and proposed offspring, then crosses them with two independent
breeding seeds (19, 20). Each population keeps the founder and three elites,
adding 12 offspring with balanced activation, horizon and edge-count coverage.
The three appended genes specify an optional second linear neighbour stride
(0 disables it), activation (0 tanh, 1 softsign, 2 clamp to [-1,1]) and
state reset interval in bytes. Each 128-target update averages gradients
across 4, 2 or 1 contiguous sequences before clipping. Context and gradient
history reset together. Scores below are comparable within this experiment.

Shakespeare and Crowley each select three finalists. Both controls advance
automatically. Rank the union by mean validation BPB across both texts plus
0.002 per heuristic cost unit. The primary gated edge costs 2, linear 1,
second edge 1 if present, and tanh, softsign and clamp cost 4, 2 and 1
respectively. These weights are assumptions about relative work. They
do not estimate joules. The winner also minimized unpenalized loss among
finalists. The 28 distinct genomes used 114 search fits (750 updates each,
seeds 301–303), reusing identical evaluations. After locking the winner,
15 fresh fits on Blake used 1,500 updates each, seeds 411–415. The same
4,096 held-out targets were scored per seed. Blake appeared in earlier
smoke checks, but played no role in this generation's ranking.

| Model | Parameters | Validation BPB | Blake test BPB |
|---|---:|---:|---:|
| Founder | 16,671 | 4.00524 | 3.69654 |
| Generation one | 16,671 | 3.88374 | 3.61567 |
| Generation two | 16,703 | 3.79223 | 3.56261 |

The selected genome [12,0,0,-2,3,2,128] won all five paired Blake runs.
It retains leaky state while removing the separate self-feedback term.
The second neighbour has 32 additional learned weights. The test covers
a single text. It cannot establish scaling, energy savings or long-range recall.

After selection, 30 more validation fits reverted one gene at a time to
its generation-one value. The raw scores use Shakespeare then Crowley,
ascending seed order. Removing the second edge cost 0.03576 BPB, restoring
tanh cost 0.03245, restoring feedback cost 0.02100 and reducing the horizon
to 32 cost just 0.00325. Reverting stride 12 to 1 improved validation by
0.01656 BPB. That variant remains unconfirmed. No reversion affected selection.

## Sample continuations

With the updated bench, run from the repository root in Bash.

```bash
for genes in '1 0 2 0 0 0 32' '1 0 1 -2 0 0 32' '12 0 0 -2 3 2 128'; do
    /tmp/zero-fly --sample corpus/shakespeare.txt 15000 301 $genes 'To be, or not to be' 'My lord, ' 'The moon '
done
```

Each model trains from scratch. Brackets mark the supplied prompt.
For each continuation the sampler draws 180 bytes from the binary tree
at per-bit temperature 0.8, using RNG seeds 12, 13, 14 in prompt order.
The model receives the most recent 32 or 128 bytes including its own output.
Non-ASCII bytes and control characters except newline print as hex escapes.

## Generation-two width sweep

Run from the repository root. Training creates a new directory. Reload
with step count zero to reproduce all three sets of samples.

```sh
sh experiments/butterfly/run-wide.sh /tmp/zero-weights 15000
sh experiments/butterfly/run-wide.sh /tmp/zero-weights 0
```

The runner uses the same two neighbours (offsets 12 and 3), gated primary
edge, linear secondary edge, clipped activation, retention shift of −2,
zero direct feedback and 128-byte context at each scale. Width W gives
514W + 255 parameters: 256W input, 255W output, 3W recurrence and 255 biases.
The offsets form three disjoint recurrent rings at W=486 and a single ring
at the other two widths. The prediction tree draws on all channels.

Every fit starts from seed 301. Training uses identical random windows with
replacement from corpus/shakespeare.txt. The last two 4,097-byte slices are
reserved for validation and test. Each score uses 4,096 next-byte predictions
in 32 non-overlapping 128-target windows. The test uses final weights.
We multiply the initial output weights by sqrt(32/W) and set the learning
rate to 0.003 sqrt(486/W). Sparse Adam freezes unvisited input and tree
rows, including their moments, with a global step for bias correction.
The remaining parameters update every step. These choices differ from
the small-model optimizer. This is a single-seed pilot on a small holdout.

The wide runner uses single-threaded static scratch space. Build each width
separately as shown in run-wide.sh. Files named WIDTH.bin contain native
little-endian FP32 inference weights from the x86-64 training host in group
order (input, tree, bias, primary edge, retention, second edge). The angle
group is empty. No optimizer or RNG state is saved. Use the matching width.
Exact floating-point reproduction can depend on CPU and compiler flags.

[Training logs and all nine samples](wide-results.txt) from 15,000 steps
(1.92 million target bytes each). Brackets delimit prompts. The sampler
uses the same bit temperature and prompt seeds as the smaller models above.

| Width | Parameters | Validation BPB | Test BPB |
|---:|---:|---:|---:|
| 486 | 250,059 | 2.754681 | 2.657771 |
| 1,945 | 999,985 | 2.698170 | 2.625959 |
| 9,727 | 4,999,933 | 2.802932 | 2.713424 |

The middle width scored best here. A larger training budget and learning
rate sweep would help separate optimization effects from capacity.

[Recurrent depth study and held-out play evaluation](DEPTH.md)

[Subword curriculum, multiscale clocks and specialist ablations](SPECIALISTS.md)
