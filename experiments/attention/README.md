# What returns

Open [Notice](https://atimics.github.io/zero/index.html) in the Living Library. The default scans twenty years, skipping the first twelve observations as a warm-up. The date menu also supports individual mornings starting at month one. Expand the disclosure for the competing details on the selected date. The earlier **A page** mode remains available.

[Protocol](PROTOCOL.md) · [Frozen browser code](https://github.com/atimics/zero/commit/33e355de7263e12afb4bc6b0d10258604bad1e47) · [Both first readings](first109.json)

## Learning target

Sixteen paired routines generate 3,840 observations per life. Each monthly observation records the two people's use, prior joint use, seasonal variation and wear. Guest changes reset shared histories. The existing household calendar supplies who is present. Other routines are imagined additions. They do not feed back into the original calendar.

A candidate requires past joint use followed by the author using an item while the other person does not. The other person may still be present. Two logistic models with 14 coefficients each estimate recurrence at least once and at least three times over the next six observations. Predictions use current and past information only. Scores sum the two probabilities after enforcing monotonicity. Thresholds of 0.5 translate the forecasts into silence, a sentence, or a longer treatment. These thresholds, scene organization, vocabulary, physical consequences and grammar constraints are designed. The existing prose model handles phrasing. No external inference or stored sentence templates.

## Validation

Training used 144,548 interruptions across four generations in both timelines, seeds 2–13. Evaluation used seeds 14–17 on the same underlying biographies. Every third month from index 12, with six subsequent observations available. We scored 6,512 dates with at least two candidates. Any maximal outcome scores a hit. Tied predictions split credit evenly.

| Predictor | Hit rate | Prediction ties |
| --- | ---: | ---: |
| Learned recurrence | 55.6% | 0 |
| Frequency over six prior observations | 46.6% | 3,787 |
| Utensil if available, otherwise uniform | 35.6% | 3,646 |
| Shuffled labels | 27.1% | 0 |

3,782 outcomes had multiple winners. On the remaining 2,730 dates, learned recurrence scored 41.6% versus 34.9% for frequency. These are correlated observations. The test measures simulated persistence, not reader preference or literary quality. The UI's highest score across twenty years was not the evaluation unit.

Seed 1 produced 2,709 long treatments, 3,689 short ones and 1,282 silences including dates without candidates across 7,680 individual mornings. Whole-life focus covered 13 object names. The two Mera pages share the same winning routine and date, with different crockery. Their forecast extends past the archive and cannot be verified there. Repetition, rigid scene order and similar voices remain visible.

## Replay from repository root

```sh
sha256sum -c experiments/attention/freeze.sha256
node experiments/attention/train.mjs | cmp - docs/attention.json
node experiments/attention/inspect.mjs
node experiments/attention/first.mjs | cmp - experiments/attention/first109.json
node --test experiments/library/*.test.mjs
python3 experiments/library/check.py
```

The browser check requires Playwright and Google Chrome. It compares offline text to the archive for both timelines.
