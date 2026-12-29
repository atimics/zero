# Parallel lives

[The poem](reading.md) · [Automatic paired lines](echo.json) · [World 42608](play.json) · [Evaluation](metrics.json)

This ZERO experiment links the [Crownless simulator](https://github.com/atimics/crownlesscarriage/tree/37549cda83a727467bcc1a50c790ab8e0a96a2f7) to private correspondence. It runs outside the shipped game. No save format changes. The four sparse experts are separate from the neural checkpoint.

## Two histories

Each seed selects two living adults from different kingdoms with different surnames. The same people, dispositions and random shocks recur in the second run. Only the opening war between kingdoms 0 and 1 changes. Each fortnight, both choose simultaneously from silence, a letter, confession of hidden affection, a vow, burning correspondence, or an attempt at repair. Each learns the other's act only afterwards. Burning is observable repudiation, even when no new letter arrived that turn. Repair need not earn forgiveness. Two outstanding vows count as mutual commitment, not marriage.

Duty, fear, trust, freedom, love, jealousy after silence and regret after rejection affect decisions. Private state stays in the experiment. Stress changes feed back into native characters. Hunger comes from each home settlement. An identity leaving the living cast ends that record. Every final simulation passed CcSimValidate.

The first design gave every complete peace pair mutual vows. An independent preference for freedom and a slower path to commitment now allow one-sided attachments. These effects reflect authored game mechanics. The actors follow the simulator's policy, while ZERO learns to forecast it. The same seed split informed development, so these scores are development results.

## Four experts

1. World predicts the direction of home hunger at the next fortnight from local conditions and recent movement.
2. Character predicts the person's next act from private state, public conditions and the last received act. Neither ID nor seed enters the predictor.
3. Dramaturge ranks exchanges by how likely they are to occupy each person's strongest memory at year's end. It uses the two acts, their surprise under the character expert, post-exchange trust, war and time. It cannot see the memory register. This measures a simulated memory rule, not human judgments of dramatic quality.
4. Poet fits 316,004 distinct position-tagged word paths on Shakespeare and Blake. It joins four-word paths at two-word pivots, vetoes source five-grams, then ranks six- and eight-word candidates. Handwritten motif sets link diplomacy, the selected turn and other observed actions to the vocabulary. The automatic echo decoder pairs common openings with contrasting endings. Generated lines frequently fail grammatically. The curated poem has a separate provenance table.

The first three models use sparse conditional counts with a backoff weight of ten. Training covers 1,600 seed pairs. The remaining 448 pairs supply 44,104 world forecasts and 45,896 individual decisions. Both histories completed all 26 decisions per person for 437 held-out seeds. Among those pairs 253 ended with mutual vows in peace, 50 in war. Counts of attempted repairs include unsuccessful ones.

| Held-out measure | Correct | Comparison |
|---|---:|---:|
| World | 37,880 / 44,104 | Training majority 29,474 |
| Character | 41,488 / 45,896 | Training majority 23,459 |
| Character on confession, vow, burn or repair | 1,084 / 2,780 | Routine guesses score zero |
| Dramaturge | 1,616 / 1,748 | Last unusual exchange 1,164 |

The showcased history is the first of 24 complete held-out examples satisfying the narrative filter. Both vow in peace, they lack mutual vows at war, and the focal character writes before burning correspondence and attempts repair during the war history. The poem imagines a voice. Its imagery does not constitute evidence of a physical ring, combat or a death.

## Reproduce with Python 3.12 on Linux

Use a clean checkout of the pinned Crownless revision with CMakeLists.txt, src/sim, src/quest and src/locomotion. Alternatively start at training with the unpacked lives directory. Run here.

```sh
sh generate.sh /path/to/crownlesscarriage /tmp/lives-data
python3 train.py /tmp/lives-data /tmp/lives-model
python3 poet.py /tmp/lives-model
python3 echo.py /tmp/lives-model
python3 -B -m unittest
```

The TSV schema is Row._fields in train.py. Arm 0 opens in peace, arm 1 at war. Each row has pre-choice values followed by action and resulting fields, then the fixed freedom trait. ACT gives the zero-based action codes. A zero memory date denotes no salient exchange. minds.json holds learned context counts. poet.tsv.gz stores the word paths with their frequencies. lines.tsv lists motif, zero-based rank and generated line.
