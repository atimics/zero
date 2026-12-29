# The Inheritance of Sorrow

[Unedited first run](Tragedies.md) · [Evidence for every scene](plays.json) · [Protocol](PROTOCOL.md) · [Forecast scores](scores.json)

## The experiment

Each seed initializes the same two adult founders twice. One opening retains the native war. The other removes it. Later diplomacy evolves in Crownless. We run 400 quarters of 91 days, with a final boundary snapshot on day 36,401. All 160 primary histories passed native validation. The native engine replaces a dead character with a newborn linked by ancestor ID. Cross-world comparisons follow households. The descendants may have different names, ages and identities.

The experiment adds a private register, a family archive and an abstract debt on a shared field. These are research mechanics outside the shipped game. A household keeps its most significant incoming message. Rejection raises the contested claim, attempted repair reduces it. At a handover the original entry survives but the reported act can change. Newborns receive no personal vows. At adulthood some check the record. Their inherited belief and debt affect trust and fear. Correspondence resumes only between adults in corresponding generations. The field is a numerical claim, not a native property transfer.

Across 562 handovers, 555 had evidence, 196 carried a false account and 57 were corrected at adulthood. Some heirs were still children at the endpoint. Seven had no letter. The primary run uses the same zero code for silence and missing evidence, so consult source_day before interpreting a report. All rows with a positive source date are checked against the original writer, recipient and act.

## ZERO

Seeds 51000–51063 train sparse world, character and dramaturge models. The last 16 seed pairs are held out. Labels are next-quarter hunger direction at the household seat, the next private act and whether an incoming message still occupies the archive ten years later. The last task is rare. Of 99 predicted retentions, 84 were correct, with 131 positive cases overall. The character expert got 410 of 971 unusual acts right. Numerical IDs are excluded from features.

The dramaturge picks the same family across both openings by summing retention probabilities for its actual bequests. The opening scenes use forecasts for the first heir at adulthood, even if the other heir is too young to exchange letters. Those are hypothetical choices. The final speaker comes from the war opening. Speech is imaginative. For instance, claims about a burial or guns are not event records.

The poet fits word counts up to trigrams and position-specific four-word paths on Shakespeare and Blake. The decoder uses authored dramatic grammar, event motifs, syllable estimates, a five-word source veto and deterministic seeded sampling. Only the closing response uses unframed path joins. The decoder was frozen at 0881006c0bb5fa0c74bfe5944e6a32dd22f791ab before any run-one verse was inspected. The same response won 15 of 16 times. The speaker in the first play repeats the corrected account where a contrast with the original rumor would have been more informative. Both issues are preserved. No lines were edited. There were 152 distinct lines out of 192. A second execution reproduced the scripts and evidence byte for byte.

## Reproduce

Run from this directory with Python 3.12, a C compiler and the [pinned simulator](https://github.com/atimics/crownlesscarriage/tree/37549cda83a727467bcc1a50c790ab8e0a96a2f7). The packaged primary and faithful directories can replace the two simulation commands.

```sh
sh generate.sh /path/to/crownlesscarriage /tmp/primary
python3 inheritance.py /tmp/primary /tmp/model
python3 chorus.py /tmp/primary /tmp/model
sh generate.sh /path/to/crownlesscarriage /tmp/faithful faithful
python3 controls.py /tmp/primary /tmp/faithful /tmp/model
python3 -B -m unittest
```

Each TSV corresponds to one seed, ordered by arm, quarter, side. Column names are R._fields in inheritance.py. Arm 0 opens at peace. Action -1 denotes ineligibility or the terminal snapshot. Actions 0–5 are wait, write, confess, vow, burn and mend. Date zero means no archive. Positive dates are absolute game days. Original is the source act. Report is the current account, including corrections. Debt is the contested share before the turn. The new fields and filed are post-decision. Do not feed these labels back as features.

## Data improvements after the frozen run

Run these after the commands above. The earlier plays remain untouched.

```sh
python3 enrich.py /tmp/primary /tmp/model/legacy.jsonl
python3 verse.py ../../corpus /tmp/model/verse.jsonl
python3 refit.py /tmp/primary /tmp/model /tmp/model/verse.jsonl
```

The evidence file separates pre-handover facts, inherited beliefs and later observations. Seven households have a null source. Among 196 wrong accounts, 57 were corrected, 70 still stood when the heir opened the archive, and 69 could not yet be checked at adulthood before the cutoff. Keep later outcomes out of the predictors. At the first adult snapshot in 16 of 32 scenes the other party was ineligible. Every opening label denotes initial diplomacy, not current hostilities. The closing speaker may still be a child.

[Controls](controls.json) repeat all 160 runs without errors during transmission. Each run uses the same exogenous shocks as its primary counterpart. Changing only that rule changed at least one act in 55 histories, affecting 4,145 decisions in total. Native feedback can subsequently change the world. These differences measure this simulation, not human behaviour. The training supplement includes only changed feature or target combinations. On 1,707 held-out contrasting examples per condition the augmented model got one additional ordinary decision and five additional faithful decisions right. This is a small gain on a selected subset.

[Refit](Refit.md) uses the same play selection, grammar and decoder with cleaner language data. Split 80,842 deduplicated lines by whole work. The 67,721 training lines exclude likely stage directions and metadata. Syllables are estimates. All 48 works stay in the source veto. [Distinct endings](refit.json) rose from two to four across the same 16 plays. The largest cluster fell from 15 to 12. This is still repetitive. The refit does not fix the grammar that collapses a corrected rumor into its replacement.
