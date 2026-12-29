"""Read chronological JSON lines on stdin. Emit one grounded reply per line."""
import argparse
import json
import sys
from pathlib import Path
from expert import answer
from memory import Memory, ranker


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model',type=Path)
    ap.add_argument('--zero',nargs=2,metavar=('PIECES','CHECKPOINT'))
    args = ap.parse_args()
    model = json.loads(args.model.read_text())
    score = ranker(*args.zero) if args.zero else None
    worlds = {}
    for line in sys.stdin:
        if not line.strip():
            continue
        row = json.loads(line)
        w = row['world']
        if w not in worlds:
            worlds[w] = Memory(model,w,score)
        e = worlds[w].ingest(w,row['day'],row['source'],row['text'])
        reply = dict(e) if e else dict(source=row['source'],unsupported=True)
        if e and 'question' in row:
            reply['answer'] = answer(model,e,row['question'])
        print(json.dumps(reply,ensure_ascii=False))


if __name__ == '__main__':
    main()
