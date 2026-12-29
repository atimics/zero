"""Compare independent NumPy and C scoring on the entire held-out split."""
import json
import math
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
for seed in (301,302):
    for mode in (0,3):
        run = root / f'{seed}-{mode}'
        log = run.with_suffix('.txt').read_text()
        result = json.loads(run.with_suffix('.json').read_text())
        for split in ('valid','test'):
            expected = float(re.findall(split+r'_bpb=([0-9.]+)', log)[-1])
            actual = result[split]['bpb']['neural']
            if not math.isclose(expected, actual, abs_tol=2e-6):
                raise ValueError((run, split, expected, actual))
            print(run.name, split, actual)
