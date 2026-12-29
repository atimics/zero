"""Build disjoint play slices. Never normalize the held-out bytes."""
import sys
from pathlib import Path

text = (Path(__file__).resolve().parents[2] / "corpus/shakespeare.txt").read_bytes()
titles = ["ALL’S WELL THAT ENDS WELL", "THE TWO NOBLE KINSMEN",
          "THE WINTER’S TALE", "A LOVER’S COMPLAINT"]
boundaries = []
for title in titles:
    marker = ("\n" + title + "\n").encode()
    if text.count(marker) != 1:
        raise ValueError(title)
    boundaries.append(text.index(marker) + 1)
a, b, c, d = boundaries
if not a < b < c < d:
    raise ValueError("unexpected play order")
out = Path(sys.argv[1])
out.mkdir()
for name, start, end in (("train", a, b), ("valid", b, c), ("test", c, d)):
    (out / name).write_bytes(text[start:end])
    print(name, start, end, end - start)
