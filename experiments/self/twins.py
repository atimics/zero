"""Sparse pairwise ranker. Only candidate histories and surface text enter."""
from life import *
from copy import deepcopy
import random

POLAR={'trust':'doubt','doubt':'trust','secure':'poor','poor':'secure','contested':'secure'}
DIRECTED={'war','love','letter','blood','fire','mercy'}
def alternatives(plan):
    for i,e in enumerate(plan[:-1]):
        if e['kind'] in DIRECTED:
            f=deepcopy(plan)
            f[i]['actor'],f[i]['target']=e['target'],e['actor']
            yield 'direction',f
            break
    for i,e in enumerate(plan[:-1]):
        if e['kind'] in ('trust','doubt'):
            f=deepcopy(plan)
            f[i]['kind']=POLAR[e['kind']]
            yield 'belief',f
            break
    if plan[0]['kind'] in POLAR and plan[0]['kind'] not in ('trust','doubt'):
        f=deepcopy(plan)
        f[0]['kind']=POLAR[f[0]['kind']]
        yield 'estate',f
    # Reverse two distinct memories, keeping the intention and cast constant.
    for i in range(len(plan)-2):
        j=len(plan)-2
        if plan[i]['kind']!=plan[j]['kind']:
            f=deepcopy(plan)
            f[i],f[j]=f[j],f[i]
            yield 'order',f
            break

def features(event,line,speaker):
    words=split(line)
    kind=event['kind']
    result=Counter('kind:'+kind+' '+w for w in words)
    for role in ('actor','target'):
        name=event[role]
        aliases={'i','me'} if name==speaker else {name.split()[0].lower()}
        for i,w in enumerate(words):
            if w not in aliases: continue
            result[role+' '+('first' if i==0 else 'later')]+=1
            result[role+' '+('self' if name==speaker else 'other')+' '+w]+=1
            if i: result[role+' after '+words[i-1]]+=1
            if i+1<len(words): result[role+' before '+words[i+1]]+=1
    return result

class Ranker:
    def __init__(self,weights=None):
        self.weights=Counter(weights or {})

    def margin(self,plan,foil,lines,who,learn=False):
        diff=Counter()
        for e,z,l in zip(plan,foil,lines,strict=True):
            if e==z: continue
            diff.update(features(e,l,who))
            diff.subtract(features(z,l,who))
        m=sum(self.weights[k]*n for k,n in diff.items())
        if learn and m<1:
            step=min(.5,(1-m)/max(1,sum(n*n for n in diff.values())))
            for k,n in diff.items():
                if n: self.weights[k]+=n*step
        return m

    def fit(self,books):
        rng=random.Random(101)
        for year in (20,45,70,95):
            batch=[(b,f) for b in books if b['year']==year for _,f in alternatives(b['plan'])]
            for _ in range(3):
                rng.shuffle(batch)
                for b,f in batch:
                    self.margin(b['plan'],f,b['final'],b['author'],True)
                    self.margin(f,b['plan'],b['counter'][str(f)],b['author'],True)
