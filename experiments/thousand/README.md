# The Thousand Tragedies

[Fixed experiment](PROTOCOL.md) · [First held-out case](samples.json) · [Audit](audit.json) · [Checkpoints](weights.json)

A hundred generations produced 10,000 eight-line works. The population search favoured familiar lines. On the same 200 unseen histories, distinct lines fell from 705 to 591 out of 1,600. Distinct endings went from 142 to 139. No five-word sequence matched either complete source, including across line breaks in each poem. The decoder can still produce poor grammar and contradictory statements. These results do not establish a literary improvement.

## Design

Four houses pass land claims, religion and private deeds to successive adult representatives every 25 years. Marriages, rival creeds, exile, local civil war, betrayal and discoveries influence later generations. Geography, hunger and border wars replay 160 existing native histories. This overlay generates 500 scenario pairs with independent scenario seeds. It does not modify the game or launch 1,000 independent native saves. Each century also runs an earlier-discovery counterfactual. It changes a tracked decision in 983 out of 1,000 cases. Earlier choices can alter later shocks through the simulation branches.

A count model fitted to training events helps select two connected events per generation, prioritizing counterfactual differences and rare events. Each event constrains a verse line's vocabulary. Thus matched theme coverage is guaranteed. The shuffled count is a control, not a rating of meaning. Names and dated events travel alongside the text. Collected lines are dramatic impressions, not statements of fact.

The poet joins four-word paths learned on training works, excludes five-word copies and samples by sparse linear preferences. Ten poet policies compete on ten common histories each generation. Ten critics compete to discriminate intact texts from corruption. Three of each survive and produce mutated children. A fixed component preserves prosody and thematic alignment. A usage ledger feeds back into selection. The archive keeps the highest-scoring works by last theme, echo and rhythm bins. All 10,000 submissions count, including repeated lines. The checkpoints are generation winners on training, not global bests. Evaluation uses matched random draws without personal history. It does not tune weights.

## Replay

From this directory with Python 3.12, use the primary directory and model/verse.jsonl from the Inheritance of Sorrow bundle. To regenerate inputs, follow ../century/README.md. The run bundle also contains the histories and compressed word bank so the first two commands can be skipped.

```sh
mkdir -p /tmp/festival
python3 houses.py /path/to/primary /tmp/festival
python3 language.py /path/to/model/verse.jsonl /tmp/festival/bank.gz
python3 evolve.py /tmp/festival
python3 reader.py /tmp/festival /tmp/Thousand-Tragedies.html
python3 -m unittest
```

All 800 evaluation records, including all four versions of case 400, appear in heldout.jsonl. Works are in works.jsonl, one per line with generation, candidate, case, arm, selected events and verse. The native seed is in histories.jsonl. Arm 1 retains the original opening war. Generation and year are independent clocks. The standalone reader embeds held-out records and requires no server.
