"""Evolve sparse architectures. Each child trains from scratch."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess

FOUNDER = (1, 0, 2, 0)
GENES = (range(1, 32), range(2), range(5), range(-2, 3))
SIZE = 12
SEEDS = (101, 102, 103)
FRESH = (211, 212, 213, 214, 215)


def breed(elites, generation, seed):
    rng = random.Random(seed + generation)
    population = {g: [] for g in elites}
    for _ in range(1000):
        if len(population) == SIZE:
            return population
        a, b = rng.choices(elites, k=2)
        child = [rng.choice(pair) for pair in zip(a, b)]
        for i in rng.sample(range(4), rng.choice([1, 1, 2])):
            child[i] = rng.choice([v for v in GENES[i] if v != child[i]])
        population.setdefault(tuple(child), [a, b])
    raise RuntimeError("no unique offspring")


def evaluate(args, genome, confirm=False):
    rows = []
    for seed in FRESH if confirm else SEEDS:
        cmd = [args.bench, "--confirm" if confirm else "--fit",
               args.confirm if confirm else args.corpus,
               str(args.steps * (2 if confirm else 1)), str(seed), *map(str, genome)]
        output = subprocess.check_output(cmd, text=True)
        row = {k: float(v) for k, v in
               (part.split("=") for part in output.split() if "=" in part)}
        if ("test_bpb" in row) != confirm:
            raise RuntimeError("unexpected evaluation split")
        rows.append(dict(seed=seed, **row))
    metric = "test_bpb" if confirm else "valid_bpb"
    return dict(genome=genome, runs=rows,
                mean_bpb=statistics.mean(r[metric] for r in rows),
                mean_seconds=statistics.mean(r["train_s"] for r in rows))


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--confirm", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--generations", type=int, default=1)
    args = parser.parse_args()
    args.bench = args.bench.resolve()
    if not 1 <= args.steps <= 5000000 or args.generations < 1:
        parser.error("invalid budget")
    result = dict(corpus=fingerprint(args.corpus), seed=args.seed,
                  steps=args.steps, generations=[])
    if args.confirm:
        result["confirmation_corpus"] = fingerprint(args.confirm)
        if result["confirmation_corpus"] == result["corpus"]:
            parser.error("confirmation needs a separate corpus")
    elites = [FOUNDER]
    for n in range(1, args.generations + 1):
        ranked = []
        for genome, parents in breed(elites, n, args.seed).items():
            record = evaluate(args, genome)
            ranked.append(dict(record, parents=parents))
            print(n, genome, round(record["mean_bpb"], 5), flush=True)
        # Deterministic ranking. Host timing is diagnostic only.
        ranked.sort(key=lambda r: (r["mean_bpb"], r["genome"]))
        elites = [r["genome"] for r in ranked[:3]]
        result["generations"].append(dict(ranked=ranked, elites=elites,
                                         next_population=list(breed(elites, n+1, args.seed))))
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.confirm:
        result["confirmation"] = [evaluate(args, g, True)
                                  for g in dict.fromkeys([FOUNDER, elites[0]])]
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
