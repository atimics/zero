"""Fit a six-feature retrieval score for ZERO's local library.

Run python3 -B experiments/library/train.py from the repository root.
The existing Crownless simulator supplies relationships with synthetic weather.
A household simulation adds object use, transfer and possible future recall.
All links from experience to attention are synthetic assumptions, not estimates
of human feelings. One observation asks whether a future cue reactivates at
least one trace of this object. Logistic regression distils this noisy process
into a browser-friendly score. Neither dialogue nor user data enter training.
"""
from collections import defaultdict
from math import exp, log
from pathlib import Path
import json
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/thousand"))
from houses import simulate

FEATURES = ("shared", "uses", "absence", "conflict", "inheritance", "recency")
OBJECTS = ("cup", "comb", "letter", "key", "needle", "cloak", "spoon")
DISCORD = {"war", "blood", "exile", "fire", "faith"}
TRAIN = 128
TEST = 32


def probe(traces, absent, owners, now, rng):
    """Saturate counts at 4 encounters, 8 uses, 2 conflicts, 2 prior owners."""
    shared = sum(person is not None for _, person, _ in traces)
    conflicts = sum(kind in DISCORD for _, _, kind in traces)
    missing = any(person in absent for _, person, _ in traces)
    recent = exp(-(now - traces[-1][0]) / 5) if traces else 0.0
    x = (min(shared / 4, 1), min(len(traces) / 8, 1), int(missing),
         min(conflicts / 2, 1), min(owners / 2, 1), recent)

    # A cue may be a family anecdote or a recollection of a specific episode.
    # Recent use fades quickly. Encounters fade more slowly. An absence,
    # conflict or handover can independently bring any old trace back.
    silence = .98 * .79 ** owners
    for year, person, kind in traces:
        silence *= 1 - .21 * exp(-(now - year) / 4) - .017
        if person is not None:
            silence *= 1 - .17 * exp(-(now - year) / 24)
        if person in absent:
            silence *= .56
        if kind in DISCORD:
            silence *= .73
    return x, int(rng.random() >= silence)


def family(seed):
    weather_rng = random.Random(seed + 715000)
    weather = [(int(weather_rng.random() < .15), weather_rng.randrange(12))
               for _ in range(100)]
    houses = [f"h{seed}-{i}" for i in range(4)]
    for early in (False, True):
        events = defaultdict(list)
        for event in simulate(2000000 + seed, houses, weather, early):
            events[event["year"]].append(event)
        # Match routine use and transfer shocks across the paired timelines.
        rng = random.Random(911000 + seed)
        cues = random.Random(322000 + seed)
        for house in houses:
            age = dict.fromkeys(OBJECTS, 0)
            for start in range(0, 100, 25):
                traces = defaultdict(list)
                absent = set()
                for year in range(start + 1, start + 26):
                    traces[rng.choice(OBJECTS)].append((year, None, "routine"))
                    for e in events[year]:
                        a, b, kind = e["actor"], e["target"], e["kind"]
                        if house not in (a.split()[-1], b.split()[-1]):
                            continue
                        if kind in ("loss", "exile"):
                            absent.add(a)
                        if a == b or kind == "loss":
                            continue
                        person = b if a.split()[-1] == house else a
                        pick = random.Random(f"{seed}-{house}-{year}-{kind}")
                        item = "letter" if kind == "letter" else pick.choice(OBJECTS)
                        traces[item].append((year, person, kind))
                for item in OBJECTS:
                    yield probe(traces[item], absent, age[item], start + 25, cues)
                    age[item] = age[item] + 1 if rng.random() < .55 else 0


def predict(w, x):
    return 1 / (1 + exp(-w[0] - sum(a*b for a, b in zip(w[1:], x))))


def fit(rows, columns):
    w = [0.] * (1 + len(FEATURES))
    rng = random.Random(102)
    order = rows.copy()
    for epoch in range(8):
        rng.shuffle(order)
        for x, y in order:
            delta = .08 * (y - predict(w, x)) / (epoch + 1)
            w[0] += delta
            for j in columns:
                w[j+1] += delta * x[j]
    return [round(value, 7) for value in w]


def loss(w, rows):
    return round(sum(-log(p if y else 1-p) for x, y in rows
                     for p in [predict(w, x)]) / len(rows), 6)


def train():
    # Entire lineages and both timelines stay together on either side.
    train_rows = [row for seed in range(TRAIN) for row in family(seed)]
    test_rows = [row for seed in range(TRAIN, TRAIN + TEST) for row in family(seed)]
    weights = fit(train_rows, range(len(FEATURES)))
    baseline = fit(train_rows, [FEATURES.index("uses")])
    metrics = dict(train_seeds=TRAIN, test_seeds=TEST, generations=4,
                   train_rows=len(train_rows), test_rows=len(test_rows),
                   synthetic_log_loss=loss(weights, test_rows),
                   uses_only_log_loss=loss(baseline, test_rows))
    assert metrics["synthetic_log_loss"] < metrics["uses_only_log_loss"]
    assert all(value > 0 for value in weights[1:])
    return dict(bias=weights[0], weights=dict(zip(FEATURES, weights[1:])),
                metrics=metrics)


if __name__ == "__main__":
    result = json.dumps(train(), indent=2) + "\n"
    (ROOT / "docs/weights.json").write_text(result, encoding="utf8")
    print(result, end="")
