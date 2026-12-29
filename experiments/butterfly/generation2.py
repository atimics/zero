"""Two-island sparse evolution from the saved generation-one population."""
import argparse
import json
from pathlib import Path
import random
import statistics
import subprocess

from evolve import FOUNDER, GENES, fingerprint

HERE = Path(__file__).resolve().parent
SEARCH = (301, 302, 303)
TEST = (411, 412, 413, 414, 415)
EXTENDED = GENES + (range(32), range(3), (32, 64, 128))


def cost(g):
    # Nominal per-channel cost of variable operators only. Not elapsed time.
    return (1 if g[1] else 2) + int(bool(g[4])) + (4, 2, 1)[g[5]]


def island(previous, seed):
    rng = random.Random(seed)
    elites = [tuple(g) + (0, 0, 32) for g in previous["elites"]]
    pool = {g: [] for g in elites + [FOUNDER + (0, 0, 32)]}
    for i in range(12):
        for _ in range(500):
            a = rng.choice(elites)
            b = tuple(rng.choice(previous["next_population"])) + (0, 0, 32)
            child = [rng.choice(pair) for pair in zip(a, b)]
            if rng.random() < .5:
                j = rng.randrange(4)
                child[j] = rng.choice([v for v in EXTENDED[j] if v != child[j]])
            # Balanced coverage of both edge counts, three operators and spans.
            child[4] = rng.choice([s for s in range(1, 32) if s != child[0]]) if i % 2 else 0
            child[5] = (i // 2) % 3
            child[6] = (32, 64, 128)[(i // 2 + i // 6 + seed) % 3]
            if tuple(child) not in pool:
                pool[tuple(child)] = [a, b]
                break
        else:
            raise RuntimeError("offspring exhausted")
    return pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=750)
    args = parser.parse_args()
    if not 1 <= args.steps <= 5000000:
        parser.error("invalid steps")
    source = HERE / "generation1.json"
    previous = json.loads(source.read_text())["generations"][0]
    corpora = {name: HERE.parents[1] / "corpus" / (name + ".txt")
               for name in ("shakespeare", "crowley", "blake")}
    hashes = {name: fingerprint(path) for name, path in corpora.items()}
    if len(set(hashes.values())) != 3:
        raise ValueError("duplicate corpus")
    results = dict(parent=fingerprint(source), hashes=hashes, steps=args.steps,
                   islands={}, trials=[])
    cache = {}

    def evaluate(g, name):
        if (g, name) in cache:
            return cache[g, name]
        test = name == "blake"
        runs = []
        for seed in TEST if test else SEARCH:
            cmd = [args.bench.resolve(), "--confirm" if test else "--fit", corpora[name],
                   str(args.steps * (2 if test else 1)), str(seed), *map(str, g)]
            output = subprocess.check_output(cmd, text=True)
            row = {k: float(v) for k, v in (x.split("=") for x in output.split() if "=" in x)}
            if ("test_bpb" in row) != test:
                raise ValueError("wrong split")
            runs.append(dict(seed=seed, **row))
        mean = statistics.mean(r["test_bpb" if test else "valid_bpb"] for r in runs)
        results["trials"].append(dict(corpus=name, genome=g, runs=runs))
        cache[g, name] = mean
        return mean

    def rank(pool, names):
        rows = []
        for g in pool:
            mean = statistics.mean(evaluate(g, name) for name in names)
            rows.append(dict(genome=g, mean_bpb=mean, cost=cost(g),
                             fitness=mean + .002 * cost(g)))
        return sorted(rows, key=lambda x: (x["fitness"], x["genome"]))

    controls = [FOUNDER + (0, 0, 32), tuple(previous["elites"][0]) + (0, 0, 32)]
    finalists = dict.fromkeys(controls)
    for i, name in enumerate(("shakespeare", "crowley")):
        pool = island(previous, 19 + i)
        rows = rank(pool, [name])
        for row in rows:
            row["parents"] = pool[row["genome"]]
        results["islands"][name] = rows
        finalists.update(dict.fromkeys(r["genome"] for r in rows[:3]))
        print(name, rows[0], flush=True)
    results["finalists"] = rank(finalists, ["shakespeare", "crowley"])
    winner = results["finalists"][0]["genome"]
    print("locked", winner, flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    results["confirmation"] = [dict(genome=g, test_bpb=evaluate(g, "blake"))
                               for g in dict.fromkeys(controls + [winner])]
    print(results["confirmation"])
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
