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
