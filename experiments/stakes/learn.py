"""Estimate the value of disclosure from counterfactual evidence sets."""
from pathlib import Path
from collections import defaultdict,Counter
from itertools import combinations
from functools import lru_cache
import json,sys,gzip,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dialogue'))
from meet import A,B,OWN,belief,packets,BRANCHES,ROOT
from reconstruct import samples,key

BUNDLES=dict(letter=('location','paper'),archive=('record',),cloak=('cloth','damage'))
OWNER=dict(letter=A,archive=A,cloak=B)

def bundle(x,k): return {v:x[v] for v in BUNDLES[k]}

def motives(w,r):
    # Strength of estate protection and of interest in the family name.
    return dict(estate=r['estate'],dispute=r['dispute'],
                need=1+max(0,6-r['estate'])/4+r['dispute']/2,
                honour=1.5 if w==B else 1.)

def ruling(p,public):
    return public.get('record') is True and p['punishment']>=.7

def utility(w,profile,p,public):
    # Prospective cost under review. Reputation is separate from money.
    win=ruling(p,public)
    money=(-2 if win else 0) if w==A else (2 if win else -1)
    honour=(p['mercy']*.35-p['punishment']) if w==A else (
        float(public.get('record') is True)-.6*p['mercy'])
    return profile['need']*money+profile['honour']*honour

def context(w,private,k,public):
    return [k,key(bundle(private,k)),key(private),key(public)]

def prefixes(parts):
    for i in range(1,len(parts)+1): yield '|'.join(parts[:i])

def examples(data,table):
    @lru_cache(None)
    def posterior(encoded): return belief(table,json.loads(encoded))
    for x,_,r,s in data:
        for k,w in OWNER.items():
            private={v:x[v] for v in OWN[w]}
            profile=motives(w,r if w==A else s)
            other=sorted(set(BUNDLES)-{k})
            for n in range(3):
                for subset in combinations(other,n):
                    public={v:x[v] for t in subset for v in BUNDLES[t]}
                    shown={**public,**bundle(x,k)}
                    a,b=posterior(key(public)),posterior(key(shown))
                    # Learn marginal value per component. Preferences are private at inference.
                    def delta(need,honour):
                        p=dict(need=need,honour=honour)
                        return utility(w,p,b,shown)-utility(w,p,a,public)
                    yield context(w,private,k,public),profile,delta(1,0),delta(0,1)

def fit(data,table):
    values=defaultdict(lambda:[0,0.,0.])
    for parts,_,money,name in examples(data,table):
        for k in prefixes(parts):
            v=values[k]
            v[0]+=1
            v[1]+=money
            v[2]+=name
    return dict(values)

def estimate(values,parts,profile,base=False):
    cash=honour=0.
    for k in prefixes(parts[:1] if base else parts):
        if k not in values: break
        n,x,y=values[k]
        cash=(x+6*cash)/(n+6)
        honour=(y+6*honour)/(n+6)
    return cash*profile['need']+honour*profile['honour']

def evaluate(data,m):
    scores=Counter()
    for parts,profile,x,y in examples(data,m['clues']):
        target=x*profile['need']+y*profile['honour']
        scores['n']+=1
        for label,base in [('bundle',True),('context',False)]:
            scores[label]+=abs(estimate(m['values'],parts,profile,base)-target)
    return {k:v/scores['n'] if k!='n' else v for k,v in scores.items()}

if __name__=='__main__':
    path,base,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    m=json.load(gzip.open(base/'dialogue.gz'))
    rows=list(map(json.loads,path.open()))
    tr=[r for r in rows if r['case']<400]
    te=[r for r in rows if r['case']>=400]
    assert {r['native'] for r in tr}.isdisjoint(r['native'] for r in te)
    m['values']=fit(samples(tr,m),m['clues'])
    metrics=evaluate(samples(te,m),m)
    metrics['training']=sum(m['values'][k][0] for k in BUNDLES)
    print(metrics,flush=True)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    with gzip.open(out/'stakes.gz','wt') as f: json.dump(m,f)
