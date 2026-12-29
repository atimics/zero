# Crownless semantic expert

Given a simulator sentence, identify its action, bind the participants, record the resulting facts, then narrate the event. This is a separate expert. ZERO's frozen 527,359-parameter subword checkpoint can choose among valid sentences. It cannot alter a fact.

## Run from this directory

```sh
python3 expert.py /tmp/semantic.json
python3 evaluate.py /tmp/semantic.json /tmp/replay.json
python3 -m unittest
python3 play.py /tmp/semantic.json <<'EVENTS'
{"world":1901,"day":61,"source":"example","text":"Rodric Tallyman joins The Unpaid Company after 5 days seeking food at Silverwick.","question":"Who did they join?"}
{"world":1901,"day":62,"source":"probe","text":"Alderwatch closes the treaty bridge."}
EVENTS
```

The default ranks sentences by frequency. To reproduce [the recorded run](results.json), extract the checkpoint bundle into /tmp/zero, install NumPy, then run

```sh
python3 evaluate.py /tmp/zero/semantic.json /tmp/replay.json --zero /tmp/zero/pieces /tmp/zero/zero.bin
```

## What the expert learns

Sparse perceptrons classify actions, label role spans, select a question focus and predict missing endings. The input omits event IDs, world seeds and annotations during prediction. Training replaces capitalized words and digits with markers. A final check requires a familiar sentence pattern after substituting roles. The dialogue bank supplies single-field questions, supplemented with 11 focus contrasts. The eight historical questions served as development checks. A fresh question, “Who joined the company?”, still produced no answer.

The four possible ending types are defined in code. The model learns which applies. An inferred result cannot update memory. Observed changes use explicit game rules, including reserve arithmetic and a shared relation key for both directions of diplomacy. A null previous value means unknown. Flows record the latest event amount, never a cumulative balance. Narration uses copy patterns from annotated responses plus one reserve template. These summaries can omit quantities. Consult the slots for exact values.

## Evidence and limits

Training used 57 distinct simulator texts from seven seeds plus 1,924 supported authored rehearsal examples. Evaluation held out seeds 1801, 1802, 1901 and 1902. Of 192 account rows, 78 lacked supported annotations, 11 differed from the original event, 55 repeated a text in that split. The resulting 48 examples include 22 training texts. This filtered replay cannot reconstruct a complete world history.

The expert recovered every annotated field on 26 previously unseen simulator texts and 104 supported authored test cases. It passed 36 synthetic role swaps plus 12 masked endings. These tests reuse familiar constructions. They measure role binding and clause selection within the schema. They do not establish general causal reasoning, unrestricted English comprehension or the accuracy of every hand-written state transition.
