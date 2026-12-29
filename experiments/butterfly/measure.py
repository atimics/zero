"""Linux single-model measurement. Optional package energy via powercap."""
import argparse
from pathlib import Path
import resource
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("bench")
parser.add_argument("corpus")
parser.add_argument("steps", type=int)
parser.add_argument("seed", type=int)
parser.add_argument("model", type=int, choices=range(-1, 5))
parser.add_argument("--energy", type=Path, help="package energy_uj path")
args = parser.parse_args()
if sys.platform != "linux":
    parser.error("RSS units require Linux")
if args.energy:
    maximum = int(args.energy.with_name("max_energy_range_uj").read_text())
    previous = int(args.energy.read_text())
    total = 0

cmd = [args.bench, args.corpus, str(args.steps), str(args.seed), str(args.model)]
with subprocess.Popen(cmd) as child:
    while True:
        try:
            code = child.wait(timeout=.1)
        except subprocess.TimeoutExpired:
            code = None
        if args.energy:
            current = int(args.energy.read_text())
            total += (current - previous) % maximum
            previous = current
        if code is not None:
            break
if code:
    sys.exit(code)
print("peak_process_KiB=", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
if args.energy and total:
    print("package_J=", total / 1e6, "training_bytes_per_package_J=",
          args.steps * 32e6 / total)
else:
    print("package_J=unavailable")
