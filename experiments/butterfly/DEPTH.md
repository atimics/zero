# Sparse recurrence across time and depth

## Evidence behind the experiment

- [Geiping et al.](https://arxiv.org/abs/2502.05171) studied extra internal iterations in a much larger language model. [Yang et al.](https://proceedings.mlr.press/v306/yang26t.html) report that performance can collapse with additional loops. We test a fixed three-layer stack with a half-strength residual path and separate state per layer. This is a new adaptation. We do not implement their stabilization algorithm or infer that more inference loops will help.
- [DeepLoop](https://arxiv.org/abs/2607.13491) studies how tied layers accumulate gradients. We compare shared with independent weights and differentiate through every layer. Our residual coefficient is a heuristic.
- [Improved state mixing](https://arxiv.org/abs/2602.12021) motivates testing connectivity separately from width. Our recurrent cells are nonlinear. We use two incoming neighbours per channel and change the upper offsets to bridge otherwise disconnected rings at width 486.
- [TinyStories](https://arxiv.org/abs/2305.07759) shows that small models can learn coherent language on curated stories. Changing genre here would confound the architecture comparison. We start by testing coverage within one genre.
- [AI-driven formal proof search](https://arxiv.org/abs/2605.22763) shows the value of checking outputs independently. A verifier can check a mathematical answer. Language loss alone cannot certify either reasoning or coherence. Our numerical checks target gradient implementation and reproducibility.

## Protocol

Run from the repository root. The output directory must be new.

```sh
sh experiments/butterfly/deep-run.sh /tmp/zero-depth
cd experiments/butterfly
cc -O3 -march=native -std=c11 -DWIDTH=486 deep.c -lm -o /tmp/deep486
for m in 0 3; do
    /tmp/deep486 "$m" 301 37883 1 /tmp/zero-depth/plays "/tmp/$m.bin" 'To be, or not to be' 'My lord, ' 'The moon '
done
```

Use zero steps to reload a model. Supply the same width and mode. Raw checkpoint files contain weights only. They do not encode connectivity. A negative step count of −1 runs numerical checks.

The prior sampler exposed about 30% of the available Shakespeare positions in 15,000 updates. Its two short holdouts were both from the final poem. Here fresh models train only on the plays before The Two Noble Kinsmen. That entire play supplies validation. The Winter’s Tale supplies the final test. Each score uses all next-byte targets in its split with a state reset every 128 bytes. Scores from the older split are not comparable.

Each pass uses 37,883 updates of 128 targets. Shuffling covers 4,849,024 distinct targets once, dropping the last 96 targets. Random sampling draws overlapping windows with replacement. The shuffling comparison also changes window alignment. The 15,000-step validation snapshot measures progress within the same run. Both random and shuffled training use the same number of updates. We keep the binary tree readout outside the stack.

| Mode | Recurrent layers | Parameters across layers | Neighbour offsets |
|---|---:|---|---|
| 0 | 1 | Single set | (12,3) |
| 1 | 3 | Shared | (12,3) throughout |
| 2 | 3 | Shared | (12,3), (17,1), (41,7) |
| 3 | 3 | Independent | As in mode 2 |

All three-layer models maintain three independent temporal states. Each upper layer averages the current lower signal with its recurrent update. The resulting vector carries into the next byte. The input, head, optimizer, initial weights and sample seeds are matched within width. Only the first mode uses the original single-state update. We compare equal training bytes. Concurrent runs make wall times approximate.

## Pilot results

[Raw scores and continuations](depth-results.txt). The pilot ran the five
configurations concurrently within each seed. Two additional runs at width 486
overlapped part of the pilot. The reproduction script runs sequentially.

Mean bits per byte at width 128 over seeds 301 and 302. Lower is better.

| Configuration | Params | Validation 15K | Validation 37,883 | Test 37,883 |
|---|---:|---:|---:|---:|
| One layer, replacement | 66,047 | 2.8342 | 2.7882 | 2.7726 |
| One layer, shuffled | 66,047 | 2.8398 | 2.8062 | 2.7766 |
| Shared, same offsets | 66,047 | 2.8404 | 2.8072 | 2.7738 |
| Shared, varied offsets | 66,047 | 2.8366 | 2.8031 | 2.7575 |
| Independent, varied offsets | 66,815 | 2.8114 | 2.7794 | 2.7387 |

Longer training helped validation in each configuration. Full coverage alone
did not beat replacement sampling on average. Both seeds improved on the test
when we varied the offsets, then improved again with independent weights.
The independent stack used about 2.7 times the elapsed training time of the
shuffled shallow control. At roughly the time of a full shallow run, the
15K deep validation score was still slightly worse than the 37,883-step
shallow score. This experiment provides no evidence of a speed advantage.

At width 486, seed 301, the shuffled single layer (250,059 parameters)
scored 2.611015 on the test versus 2.583889 for independent layers with
varied offsets (252,975 parameters). Validation was 2.618374 and 2.601789.
Training took 119 and 298 seconds respectively. The single layer after its
full run still beat the deep model at 15,000 steps (2.647313 validation)
for similar time. Both checkpoints reproduced test scores and samples
exactly after reload. This follow-up uses the same plays and one seed.
Outputs still have poor word formation. No new corpus was added.
