# The watch at Thornford

[Forecasts](report.json) · [Three linked events, scripted verse and raw continuation](scene.json) · [All 135 unscripted lyric candidates](candidates.txt)

## What changed in a week?

The native Crownless simulator generated 52 successive weeks per run. Every seed ran twice, once with the original opening war, once with opening diplomacy set to peace. Both evolved normally after initialization. Each final state passed CcSimValidate. Day 1 plus 52 weekly snapshots give 217,088 records in 4,096 runs. The pairs share starting conditions. They are not independent samples.

Seeds 30000–31599 trained a standalone ZERO expert with sparse conditional counts and recurrent memory. Seeds 31600–32047 were held out in both arms. Every forecast uses the current observed state and earlier history. This is a rolling one-week test, not a year of autonomous predictions. The forecasts exclude seeds, names, text and future fields. There is no gradient update to the literary model.

| Held-out opening war | Correct | Comparison |
|---|---:|---:|
| Town hunger rises, falls or holds | 129,832 / 139,776 | 90,140 unchanged |
| Watch, accusation or quiet | 22,273 / 23,296 | 20,384 quiet |
| Encounter occurs | 22,904 / 23,296 | 22,848 from repeating every eight weeks after first contact |
| Watch versus accusation given an encounter | 2,166 / 2,912 | 2,165 always watch |

The calendar explains much of the timing score. The game gates encounters on a seed-dependent eight-week schedule. Its choice of friendship versus blame depends on hidden identity bits. The expert selected blame on only seven of 2,912 encounters. Four were correct. The peace arm had no such encounters. No claim about romance follows from these labels. Blame is an accusation, never proof of guilt.

The JSON metrics use class zero for the baseline except for the conditional direction task, which uses the training majority. For that task class zero is watch, so change counts refer to blame. The encounters file retains correctly timed predicted encounters, including wrong directions. Use all rows for scoring.

## What belongs to the poet?

The scene finder searches those retained examples for two watch partners who feature in successive accusations, with a shared surname across the accusers. This deliberately selects a dramatic arc after prediction. Names and places come from the observations. A surname does not establish kinship. The displayed day is the end of the forecast window.

* stage.py supplies original dramatic lines with alternatives. The frozen literary ZERO checkpoint ranks variants. Pay, the bell, the wall, the password and love are inventions. Its separate free continuation is incoherent.
* lyric.py trains forward and backward word transitions on the repository's Shakespeare corpus. It grows lines from event motifs, filters for roughly ten syllables and rejects every matching five-word span in that corpus. Day and candidate index identify each raw line. Many fail grammatically. Selected examples include 225.30, 281.15 and 337.1. The motifs are hand-selected. No line skeleton is given to this sampler.

## Reproduce

Use Python 3.12 and a C compiler on Linux. Run from this directory. The [pinned simulator](https://github.com/atimics/crownlesscarriage/tree/37549cda83a727467bcc1a50c790ab8e0a96a2f7) needs CMakeLists.txt, src/sim, src/quest and src/locomotion. Skip the first command with the packaged worlds directory.

```sh
sh generate.sh /path/to/crownlesscarriage /tmp/worlds
python3 learn.py /tmp/worlds /tmp/trained
cc -O3 -shared -fPIC voice.c -lm -o /tmp/voice.so
python3 stage.py /tmp/trained /tmp/voice.so > /tmp/scene.json
python3 lyric.py /tmp/scene.json > /tmp/candidates.txt
python3 -B -m unittest
```

TSV columns are seed, opening war flag, day, war count, army casualty total, relationship count, weekly social magnitude (2 watch, -2 accusation, 0 neither), actor, target, town, resulting trust, affinity, source text. Missing event fields use dashes or zero. Remaining columns each describe a settlement as name, hunger, stock, incoming, production, consumption, security, prosperity. Character names resolve from entity IDs because the event log truncates some names.
