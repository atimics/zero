# The circulating library

[Read Society](https://atimics.github.io/zero/index.html?reading=society) · [Protocol](PROTOCOL.md) · [Frozen code](https://github.com/atimics/zero/commit/b1bebfb78dfa8359fd31ad7116d9f587167427bf) · [32 first publications](first111.json)

Choose a writer, then follow a name to open another manuscript. Trace this manuscript shows what the writer had read before publication and which later writers had access. Withholding a publication reruns that history without it. A changed work can be as small as a different attribution. This intervention is separate from the unedited first run.

## Learning from consequences

Each world has sixteen writers in four generations. One publication per author, in archive order. Within a generation, later writers can read earlier publications. Directed trust influences delivery. A reader may copy, lend, seal, reconcile or break contact. Copies can cross generations through a family archive. The author deposits an original, so some transmission is independent of peer approval. Reactions affect later circulation. They do not retroactively alter the source histories.

The policy chooses unordered propositions drawn from monthly object histories and recorded relationships. The previous local language model orders role tokens by beam search. Novel counts guide joins and timing phrase placement. There are no sentence templates, retrieved passages, external inference or reranking of completed manuscripts. The model still relies on designed vocabulary, inflected role phrases, semantic rules, time modifiers and grammar constraints. Items are grouped by time with a two-object focus. Prior reading affects vocabulary preferences and rhythm. A rule attributes a shared noun to one earlier text that actually mentions it. This is lexical overlap, not evidence that the author understood that earlier work.

One run of policy gradient training used seeds 2–33 across both histories, 1,024 works. A cohort baseline centers the reward. Direct reward uses changes in trust, copying, reconciliation and penalties for concealment and exclusion. Later access adds 0.14 per reader, capped at four. The reward function uses authored social cues, so the policy can learn to flatter those cues. A separate control shuffles credit within cohorts. Seeds 34–41 reuse the biographies with new household draws. The first manuscripts used seed 1 after the freeze.

| Held-out results per 256 works | Initial | Shuffled credit | Trained |
|---|---:|---:|---:|
| Copies | 527 | 503 | 574 |
| Reconciliations | 169 | 149 | 190 |
| Concealments plus exclusions | 21 | 24 | 5 |
| Later-generation readings | 826 | 815 | 889 |

[Metrics](metrics.json) count individual actions. One manuscript can produce several. A reconciliation means simulated trust crossed zero. These are correlated results from one invented readership. Human literary quality is unmeasured.

## Checks

Mera read ten earlier works in the original timeline and eleven in early discovery. Withholding each cited author separately changed 9 of 11 later texts for Alma, 1 of 4 for Willem. See [removal](removal.json). The [overlap audit](overlap.txt) counts distinct matching ten-word sequences against the four novels, prior archived finals, then manuscripts available to each writer. One match occurred for Maud in the original history, none for Mera. Shorter repetitions are frequent.

From the repository root with Node 24, Python 3 and the four text files identified in experiments/page/train.py for the overlap audit only:

```sh
sha256sum -c experiments/society/freeze.sha256
node experiments/society/train.mjs 2> /tmp/society-metrics.json | cmp - docs/patronage.json
node experiments/society/first.mjs | cmp - experiments/society/first111.json
node experiments/society/withhold.mjs | cmp - experiments/society/removal.json
python experiments/society/check.py /path/to/texts
node --test experiments/library/*.test.mjs
python experiments/library/check.py
```

The last check requires Playwright and Chrome. It tests both texts offline and exercises the withholding control.
