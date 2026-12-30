"""Grow signs from situated concepts. All order comes from dependency counts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reflection'))
from reflect import *
import random
from functools import lru_cache

# Unordered lexical anchors of the four history variables and four material traits.
ANCHORS=[
 ('trust','doubt'),('peace','blood'),('judgment','mercy'),('loss','love'),
 ('plenty','need'),('peace','strife'),('poverty','wealth'),('secret','light')]
def evidence95(x,i):
    cols=[0,2,7,8,9] if i==0 else [3,5,10,11,12]
    own=x[:,cols]
    return np.column_stack((own,x[:,6] if i else np.zeros(len(x),int)))

def target(x,i,day):
    if not day: return x[:,13:17].astype(float)
    e,n,w,d,_,_=evidence95(x,i).T
    return np.column_stack((n,d>0,w/10,e))

def route(x,tree):
    leaf=np.zeros(len(x),int)
    for node,j,cut,left,right in tree:
        active=leaf==node
        leaf[active]=np.where(x[active,j]<=cut,left,right)
    return leaf

def grow(x,y,tree):
    leaves=route(x,tree)
    best=None
    for node in np.unique(leaves):
        sel=leaves==node
        u,v=x[sel],y[sel]
        avg=v.mean(0)
        for j in range(x.shape[1]):
            for cut in np.unique(u[:,j])[:-1]:
                a=u[:,j]<=cut
                if min(a.sum(),(~a).sum())<96: continue
                gain=((v[a].mean(0)-avg)**2).sum()*a.sum()*len(a)/(~a).sum()
                choice=(float(gain),int(node),j,int(cut))
                if best is None or choice>best: best=choice
    if best is None or best[0]<1: return
    _,node,j,cut=best
    tree.append([node,j,cut,len(tree)*2+1,len(tree)*2+2])

class Forge:
    def __init__(self,m):
        self.m=m
        self.rng=random.Random(95)
        self.nouns=sorted({n for group in m['symbols'].values() for n in group}|{w for pair in ANCHORS for w in pair})
        self.verbs=sorted(v for v in m['verbs'] if m['syntax']['tags'][v].get('VBD',0)>=max(m['syntax']['tags'][v].values()))
        self.rules=m['syntax']['rules']
        self.det=max((sum(v.values()),k.split('/')[2].split('|')[0]) for k,v in self.rules.items()
                     if k.startswith('DT/det/') and k.endswith('|@'))[1]

    @lru_cache(None)
    def sim(self,a,b):
        return ch.engine.affinity(self.m['poet'],[a],[b])

    @lru_cache(None)
    def role(self,role,n):
        return {v:2*self.sim(v,n)+math.log1p(self.m['relations'].get(' '.join((role,v,n)),0))
                for v in self.verbs}

    @lru_cache(None)
    def productions(self,pos,role,required,allowed):
        prefix=pos+'/'+role+'|'
        options=[]
        for k,v in self.rules.items():
            if k.startswith(prefix):
                deps=set(k[len(prefix):].split())-{'@'}
                if required<=deps<=allowed:
                    options.append((sorted(deps),sum(v.values())))
        return options

    def realize(self,nouns,verb):
        # Sample attested productions by valency, never set word order.
        def rule(tag,role,require,allow):
            opts=self.productions(tag,role,frozenset(require),frozenset(allow))
            orders,counts=zip(*opts)
            return self.rng.choices(orders,counts)[0]
        slots=rule('VBD','root',nouns,nouns)
        children={}
        for rel in slots:
            head,modifier=nouns[rel]
            need={'compound'} if modifier else set()
            edges=rule('NN',rel,need,need|{'det','nmod:poss'})
            nodes={}
            for edge in edges:
                if edge=='det': nodes[edge]=('DT',self.det,{})
                if edge=='compound': nodes[edge]=('NN',modifier,{})
                if edge=='nmod:poss':
                    owners=[k.split('/')[2].split('|')[0] for k in self.rules
                            if k.startswith('PRP$/nmod:poss/') and k.endswith('|@')]
                    owner=self.rng.choices(owners,[sum(self.rules['PRP$/nmod:poss/'+w+'|@'].values()) for w in owners])[0]
                    nodes[edge]=('PRP$',owner,{})
            children[rel]=('NN',head,nodes)
        return surface(self.m,('VBD',verb,children))

    def invent(self,delta,day,parents,used):
        anchors=[(abs(v),ANCHORS[4*day+j][int(v>0)]) for j,v in enumerate(delta)]
        scores={n:sum(w*(self.sim(a,n)+self.m['symbols'].get(a,{}).get(n,0))
                      for w,a in anchors) for n in self.nouns}
        scale=max(scores.values()) or 1.
        def draw():
            return max(self.nouns,key=lambda w:scores[w]/scale+self.rng.random()*.9-.2*used[w])
        pool=[]
        for trial in range(32):
            roots=[draw(),draw()]
            lineage=[]
            mod=['','']
            if parents:
                p=self.rng.choice(parents)
                k=trial%2
                roots[k]=p['nouns'][('nsubj','obj')[k]][0]
                lineage.append(p['id'])
                if trial%3:
                    donor=self.rng.choice(parents)
                    mod[1-k]=donor['nouns'][('obj','nsubj')[k]][0]
                    lineage.append(donor['id'])
            parts=[n for n in roots+mod if n]
            if len(set(parts))!=len(parts): continue
            l=self.role('agent',roots[0])
            r=self.role('patient',roots[1])
            v=max((v for v in self.verbs if v not in parts),key=lambda t:l[t]+r[t]+min(l[t],r[t])+.48*self.rng.random()-.32*used[t])
            nouns=dict(zip(('nsubj','obj'),zip(roots,mod)))
            line=self.realize(nouns,v)
            lex=ch.engine.lexical(self.m['poet'],line['text'][:-1].split())
            score=l[v]+r[v]+sum(scores[n]/scale-.25*used[n] for n in parts)+.23*lex-.24*used[v]
            pool.append((score,dict(nouns=nouns,verb=v,parents=sorted(set(lineage)),**line)))
        return max(pool,key=lambda z:z[0])[1] if pool else None
