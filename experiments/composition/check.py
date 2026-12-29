"""Compare identical adjacent transpositions on a disjoint literary split."""
import gzip, json, sys, random, math
from pathlib import Path
from lyric import Grammar,tagger
from collections import Counter
from perform import concepts,say


def evaluate(data,out):
    rng=random.Random(400)
    m=json.load(gzip.open(out/'syntax.gz'))
    lex=json.load(gzip.open(out/'lyric.gz'))
    g=Grammar(lex)
    tag=tagger(m)
    def grammar(w):
        t=tag(w)
        return g.score(w)+sum(lex['pmi'].get(a+' '+b,-10) for a,b in zip(t,t[1:]))/len(t)
    tests=Counter()
    for r in map(json.loads,data.open()):
        if r['split']!='test': continue
        w=r['tokens']
        i=rng.choice([k for k in range(len(w)-1) if w[k]!=w[k+1]])
        v=w[:]
        v[i],v[i+1]=v[i+1],v[i]
        tests['total']+=1
        for name,score in [('bigram',g.score),('with_tags',grammar)]:
            diff=score(w)-score(v)
            tests[name]+=int(diff>0)+.5*int(diff==0)
    (out/'literary-test.json').write_text(json.dumps(tests,indent=2)+'\n')
    print(tests)


if __name__=='__main__': evaluate(*map(Path,sys.argv[1:]))
