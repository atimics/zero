"""Estimate reaction magnitudes and simulate private, decaying memories."""
from pathlib import Path
from collections import defaultdict,Counter
import json,sys,math,gzip,importlib.util
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'consequence'))
from learn import CASE,VOICE,BRANCHES,visible,engine

def reactions(path):
    spec=importlib.util.spec_from_file_location('parallel',ROOT/'lives/train.py')
    parallel=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parallel)
    sums=Counter()
    n=Counter()
    turns=0
    for seed,arms in parallel.stories(path):
        if seed>=42600: break
        for pair in arms:
            for chain in pair:
                for r,q in zip(chain,chain[1:]):
                    turns+=1
                    own,received=parallel.ACT[r.action],parallel.ACT[q.last]
                    for key,diff in [('own_'+own,q.regret-r.regret),
                                     ('received_'+received,q.trust-r.trust),
                                     ('hurt_'+received,q.jealous-r.jealous)]:
                        sums[key]+=diff
                        n[key]+=1
    return dict(turns=turns,support=n,means={k:sums[k]/v for k,v in n.items()})

# Years rather than fortnights. These persistence scales are assumptions.
HALF=dict(trust=10,longing=14,resentment=6,guilt=18,grief=12)

class Mind:
    def __init__(self):
        self.year=None
        self.level=dict.fromkeys(HALF,0.)
        self.episodes=[]
    def tick(self,y):
        dt=y-self.year if self.year is not None else 0
        assert dt>=0
        for k,t in HALF.items(): self.level[k]*=2**(-dt/t)
        self.year=y
    def shift(self,k,value):
        self.level[k]=max(0.,min(1.,self.level[k]+value))

def advance(minds,e,r,echo=True):
    a,b=minds[e['actor']],minds[e['target']]
    k=e['kind']
    for person in (a,b): person.tick(e['year'])
    # Normalize the measured experience of repudiation to one unit of harm.
    hurt=-r['received_burn']
    remorse=r['own_burn']/hurt
    repair=r['received_mend']/hurt
    wound=r['hurt_burn']/hurt
    bond=r['received_confess']/hurt
    def injured(person):
        person.shift('trust',-1)
        person.shift('resentment',wound)
    if k in ('love','marriage'):
        for person in (a,b):
            person.shift('trust',bond)
            person.shift('longing',bond)
    if k=='exile':
        for person in (a,b): person.shift('longing',bond)
    if k=='letter':
        if e['belief']: b.shift('trust',repair)
        else: injured(b)
    if k=='blood':
        a.shift('guilt',remorse*.35)
        injured(b)
    if k=='secret':
        if e['truth']:
            a.shift('trust',repair)
            a.shift('resentment',-wound)
            if echo and 'blood' in a.episodes: a.shift('guilt',remorse)
        else: injured(a)
    if k=='mercy':
        a.shift('resentment',-wound)
        b.shift('trust',repair)
        b.shift('resentment',-repair)
        # Forgiving another is not self-repair.
    if k=='peace':
        for person in (a,b): person.shift('trust',repair)
    if k=='loss':
        b.shift('grief',bond+b.level['longing'])
        if echo:
            if 'love' in b.episodes: b.shift('longing',bond)
            if 'blood' in b.episodes and b.level['guilt']>0:
                b.shift('guilt',remorse*.35)
    a.episodes.append(k)
    if a!=b: b.episodes.append('received_'+k)


def simulations(rows,r):
    for row in rows:
        for branch in BRANCHES:
            pairs=defaultdict(list)
            for e in row[branch]:
                if e['kind'] not in ('war','legacy'):
                    pairs[tuple(sorted((e['actor'],e['target'])))].append(visible(e))
            for seq in pairs.values():
                minds=defaultdict(Mind)
                for i,e in enumerate(seq):
                    advance(minds,e,r)
                    if e['kind'] not in ('letter','secret'): continue
                    task='peace' if e['kind']=='letter' else 'mercy'
                    actor=e['target'] if task=='peace' else e['actor']
                    label=int(any(f['kind']==task for f in seq[i+1:]))
                    immediate=defaultdict(Mind)
                    advance(immediate,e,r)
                    yield task,label,minds[actor].level.copy(),immediate[actor].level.copy()

def features(d):
    return [1.]+[d[k] for k in HALF]

def predict(w,d):
    return 1/(1+math.exp(-sum(a*b for a,b in zip(w,features(d)))))

def fit(data,index):
    # Aggregate identical states before fitting a logistic decision head.
    counts=Counter((tuple(x[index].items()),x[1]) for x in data)
    rows=[(dict(f),y,n) for (f,y),n in counts.items()]
    w=[0.]*(len(HALF)+1)
    for _ in range(300):
        g=[0.]*len(w)
        for d,y,n in rows:
            error=(y-predict(w,d))*n
            for i,v in enumerate(features(d)): g[i]+=error*v
        w=[a+.85*b/len(data) for a,b in zip(w,g)]
    return w

def train(path,react):
    rows=list(map(json.loads,path.open()))
    tr=[r for r in rows if r['case']<400]
    te=[r for r in rows if r['case']>=400]
    assert {r['native'] for r in tr}.isdisjoint(r['native'] for r in te)
    data=list(simulations(tr,react))
    held=list(simulations(te,react))
    weights={}
    stats={}
    for task in ('mercy','peace'):
        a=[x for x in data if x[0]==task]
        b=[x for x in held if x[0]==task]
        stats[task]=dict(train=len(a),test=len(b),positives=sum(x[1] for x in b))
        weights[task]={}
        for label,index in [('persistent',2),('immediate',3)]:
            w=fit(a,index)
            weights[task][label]=w
            stats[task][label]=sum((predict(w,x[index])-x[1])**2 for x in b)/len(b)
    return weights,stats

if __name__=='__main__':
    raw,path,base,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    m=reactions(raw)
    print(m,flush=True)
    m['heads'],m['scores']=train(path,m['means'])
    print(m['scores'],flush=True)
    (out/'training.json').write_text(json.dumps(m,indent=2)+'\n')
    checkpoint=json.load(gzip.open(base/'model.gz'))
    checkpoint['affect']=m
    with gzip.open(out/'mind.gz','wt') as f: json.dump(checkpoint,f)
