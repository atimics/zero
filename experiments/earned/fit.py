"""Refit sparse ZERO and estimate memory retrieval from actors' pasts."""
from collections import Counter,defaultdict
import json,sys,gzip,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'meaning'))
import train,engine
from lyric import tagger


def memories(events):
    pairs=Counter()
    history_count=Counter()
    transitions=Counter()
    n=0
    for row in map(json.loads,events.open()):
        if row['case']>=400: continue
        for branch in ('events','early_discovery'):
            history=defaultdict(dict)
            for e in row[branch]:
                k=e['kind']
                for who in sorted({e['actor'],e['target']}):
                    h=history[who]
                    for prior,day in h.items():
                        weight=1/math.sqrt(1+e['year']-day)
                        pairs[k,prior]+=weight
                        history_count[prior]+=weight
                        transitions[k]+=weight
                        n+=weight
                    h[k]=e['year']
    return {k+' '+p:math.log((v+1)*n/(history_count[p]*transitions[k])) for (k,p),v in pairs.items()}


def relations(lines,m):
    # Count noun and object preferences near finite past verbs in the training partition.
    tags=tagger(m)
    rel=Counter()
    verbs=Counter()
    total=Counter()
    for row in map(json.loads,lines.open()):
        if row['split']!='train': continue
        words=row['tokens']
        t=tags(words)
        for i,pos in enumerate(t):
            if pos!='VBD': continue
            for role,step in [('agent',-1),('patient',1)]:
                for j in range(i+step,i+step*5,step):
                    if not 0<=j<len(words) or t[j].startswith('VB'): break
                    if t[j].startswith('NN'):
                        rel[role,words[i],words[j]]+=1
                        verbs[role,words[i]]+=1
                        total[role,words[j]]+=1
                        break
    return {' '.join([r,v,w]):round(c/math.sqrt(verbs[r,v]*total[r,w]),6) for (r,v,w),c in rel.items()}


if __name__=='__main__':
    ud,lines,events,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    m=train.syntax.train(ud/'en_ewt-ud-train.conllu')
    poet=train.verse(lines,m)
    del poet['images']
    model=dict(syntax=m,poet=poet,guard=train.fit_guard(events),memory=memories(events),
               relations=relations(lines,m))
    print(m['n'],model['guard']['events'],len(model['memory']),len(model['relations']))
    with gzip.open(out/'earned.gz','wt') as f: json.dump(model,f)
