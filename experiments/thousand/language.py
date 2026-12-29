"""Learn a bank of new lines by joining 4-word paths on 2-word pivots."""
import sys, math, json, gzip
from pathlib import Path
from collections import Counter, defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lives'))
from poet import paths, five, tokens
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'century'))
from verse import syllables

TOPICS={
'love':'love heart kiss dear beloved lips sweet beauty eyes rose',
'faith':'god faith heaven soul grace prayer church saint pray holy',
'marriage':'vow vows bride wife husband oath marry wedding ring hand',
'letter':'letter paper pen ink seal hand write words read book',
'secret':'secret hidden hide tongue truth false lie silence speak know',
'loss':'grief tears sorrow lost death grave dead mourn weep dust',
'blood':'blood revenge sword kill blade wound hate murder slain',
'war':'war arms fight army battle soldiers drum field sword king',
'exile':'home banish exile stranger leave go return farewell alone gone',
'legacy':'father mother house child name son daughter land crown heir',
'peace':'peace rest sleep morning garden spring light summer day sun',
'mercy':'pardon forgive mercy grace gentle kind pity tears again',
'fire':'fire burn flame ashes smoke heat light torch',
}
ROOT=Path(__file__).resolve().parents[2]/'corpus'


def banned():
    out=set()
    for name in ['blake','shakespeare']:
        out.update(five(tokens((ROOT/(name+'.txt')).read_text())))
    return out


def build(data,dest):
    lex=defaultdict(set)
    for k,ws in TOPICS.items():
        for w in ws.split(): lex[w].add(k)
    edges=Counter()
    freq=Counter()
    upper=Counter()
    with data.open() as f:
        for row in map(json.loads,f):
            if row['split']!='train': continue
            t=row['tokens']
            freq.update(t)
            upper.update(w.lower() for w in row['text'].split()[1:] if w.istitle())
            if len(t)<6: continue
            edges['start',*t[:4]]+=1
            edges['end',*t[-4:]]+=1
            for i in range(1,len(t)-4):
                edges['mid',*t[i:i+4]]+=1
    proper={w for w in upper if upper[w]>.28*freq[w]}-{'i','god','heaven'}
    weak=set('a an the to of if at for or by his my and that nor is be thy in with so as than her out it was from would should can shall might some upon then their do may he she whose which'.split())
    groups=defaultdict(list)
    for w,n in paths(edges,banned(),set(lex)):
        if w[-1] in weak or proper.intersection(w) or len(set(w))<len(w)-1: continue
        if any(a==b for a,b in zip(w,w[1:])): continue
        # Rhythm, path support, line closure, expression.
        syll=sum(syllables(x) for x in w)
        if not 6<=syll<=12: continue
        meter=max(0,1-min(abs(syll-t) for t in (8,10))*.35)
        support=min(1,math.log1p(n)/5)
        close=int(w[-1] in lex)
        opening=int(w[0] in 'i we thou my you what how why give take come let our who where when o'.split())
        score=1.5*opening+support+meter+.7*close-.4*(len(set(w))<len(w))
        for topic in sorted(set().union(*(lex.get(x,set()) for x in w))):
            groups[topic].append((score+int(topic in lex.get(w[-1],set())),w,meter,support))
    result={}
    for topic,group in groups.items():
        used=Counter()
        result[topic]=[]
        for _,w,meter,support in sorted(group,reverse=True):
            if used[w[:3]]>=3: continue
            result[topic].append([list(w),meter,round(support,4)])
            used[w[:3]]+=1
            if len(result[topic])==350: break
    assert set(result)==set(TOPICS)
    print({k:len(v) for k,v in result.items()})
    with gzip.open(dest,'wt') as f: json.dump(result,f)


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
