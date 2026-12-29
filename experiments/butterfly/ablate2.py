"""Post-selection sensitivity on validation only. Never read Blake scores."""
import json
from pathlib import Path
import statistics
import subprocess
import sys

from generation2 import HERE, SEARCH

result = json.loads((HERE / "generation2.json").read_text())
champion = result["finalists"][0]["genome"]
previous = json.loads((HERE / "generation1.json").read_text())
reference = previous["generations"][0]["elites"][0] + [0, 0, 32]
rows = []
for i, label in enumerate(["stride", "linear", "feedback", "shift", "second", "activation", "horizon"]):
    if champion[i] == reference[i]:
        continue
    genome = champion.copy()
    genome[i] = reference[i]
    scores = []
    for name in result["islands"]:
        path = HERE.parents[1] / "corpus" / (name + ".txt")
        for seed in SEARCH:
            output = subprocess.check_output([Path(sys.argv[1]).resolve(), "--fit", path,
                                              str(result["steps"]), str(seed), *map(str, genome)],
                                             text=True)
            scores.append(float(output.split("valid_bpb=")[1]))
    delta = statistics.mean(scores) - result["finalists"][0]["mean_bpb"]
    print(label, delta, flush=True)
    rows.append(dict(reverted=label, genome=genome, valid_bpb=scores, delta=delta))
Path(sys.argv[2]).write_text(json.dumps(rows, indent=2) + "\n")
