"""Pair six-word lines by a shared opening and opposed endings."""
from collections import defaultdict
from pathlib import Path
import json, sys, math

# Motif vocabularies for corresponding moments, never whole lines.
AXES=[
 ('attachment','love heart kiss joy dear sweet bride','arms war fight sword steel field foe'),
 ('promise','vow ring oath ever true faith hand','silence dust ashes fire smoke shame cold'),
 ('distance','morning day spring light summer dawn','night words alone again never more'),
 ('voice','words pen ink lips letter tongue','arms drum death blood grave sword'),
]


def pair_lines(cues,rows):
    idx=[defaultdict(list),defaultdict(list)]
    for key,n,text in rows:
        w=text.split()
        if len(w)!=6 or len(set(w))<6: continue
        for side in (0,1):
            if key in cues[side]:
                idx[side][tuple(w[:4])].append((int(n),key,w))
    used=set()
    for name,light,dark in AXES:
        options=[]
        for prefix in sorted(idx[0].keys() & idx[1].keys()):
            if prefix in used: continue
            a=[r for r in idx[0][prefix] if r[2][-1] in light.split()]
            b=[r for r in idx[1][prefix] if r[2][-1] in dark.split()]
            for n,k,w in a:
                for m,h,v in b:
                    score=2*(w[4]==v[4])-math.log1p(m)-math.log1p(n)
                    options.append((score,prefix,k,n,' '.join(w),h,m,' '.join(v)))
        if not options: continue
        _,prefix,k,n,line,h,m,reply=max(options)
        used.add(prefix)
        yield dict(axis=name,peace=line,war=reply,sources=[[k,n],[h,m]])


if __name__=='__main__':
    root=Path(sys.argv[1])
    cues=json.loads((root/'cues.json').read_text())
    with (root/'lines.tsv').open() as f:
        print(json.dumps(list(pair_lines(cues,(line.rstrip().split('\t') for line in f))),indent=2))
