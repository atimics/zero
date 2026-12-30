"""Text-only multi-task logistic reader with conditional purpose heads."""
from samples import *
import numpy as np

EVENTS=('war','marriage','peace','faith','secret','exile','blood','mercy','fire')
LABELS=('future','warn','pardon')+EVENTS
MASK=set(EVENTS).union(*CUES.values(),{'letter','love','legacy'})

def target(person,role,motive):
    return np.array([role=='future',motive=='warn',motive=='pardon']+
                    [e in person['events'] for e in EVENTS],float)

def features(line,masked=False):
    for i,w in enumerate(line):
        if masked and w in MASK: continue
        yield w
        if i and not (masked and line[i-1] in MASK):
            yield line[i-1]+' '+w

def fit(books,path):
    rows=[]
    freq=Counter()
    for w in books:
        y=target(w['private'],w['role'],w['motive'])
        active=np.ones(len(y))
        active[2 if y[0] else 1]=0
        for key in ('draft','final'):
            words=[f for line in w[key] for f in features(split(line))]
            freq.update(words)
            rows.append((w['year'],words,y,active))
    vocab=['']+sorted(f for f,n in freq.items() if n>=4)
    index={w:i for i,w in enumerate(vocab)}
    data=[(year,np.array([0]+[index[f] for f in words if f in index]),y,active)
          for year,words,y,active in rows]
    W=np.zeros((len(vocab),len(LABELS)))
    rng=random.Random(100)
    for gen,t in enumerate((20,45,70,95),1):
        batch=[r for r in data if r[0]<=t]
        for epoch in range(6):
            rng.shuffle(batch)
            for _,ids,y,active in batch:
                pred=1/(1+np.exp(-W[ids].sum(axis=0)))
                np.add.at(W,ids,.017*active*(y-pred))
            W*=.98
        path.with_name(path.stem+str(gen)+'.json').write_text(json.dumps(
            dict(zip(vocab,W.round(7).tolist())),separators=(',',':')))
        print(path.stem,t,len(batch),len(vocab),flush=True)

class Reader:
    def __init__(self,path):
        self.w={k:np.array(v) for k,v in json.loads(path.read_text()).items()}
        self.bias=self.w['']

    def vector(self,line,masked=False):
        return sum((self.w[f] for f in features(line,masked) if f in self.w),
                   np.zeros(len(LABELS)))

    def read(self,lines,masked=False):
        z=sum((self.vector(split(l),masked) for l in lines),self.bias)
        return 1/(1+np.exp(-z))

    def revise(self,pools,prior,person,role,motive,hidden):
        y=target(person,role,motive)
        weights=np.array([1.2,1.4*y[0],1.4*(1-y[0])]+[.28]*len(EVENTS))
        def utility(z):
            return -np.logaddexp(0,z*(1-2*y)) @ weights
        lines=prior.copy()
        vectors={l:self.vector(l) for pool in pools for _,l in pool}
        for turn in range(2):
            for i,pool in enumerate(pools):
                others=lines[:i]+lines[i+1:]
                context=sum((vectors[l] for l in others),self.bias)
                used={p for l in others for p in zip(l,l[1:])}
                def score(item):
                    fluency,l=item
                    repeats=sum(p in used for p in zip(l,l[1:]))
                    return (utility(context+vectors[l])+.48*fluency+.15*(l==prior[i])
                            -.55*repeats-1.6*(hidden in l))
                lines[i]=max(pool,key=score)[1]
        return lines

if __name__=='__main__':
    root=Path(sys.argv[1])
    for name in ('inner','outside'):
        p=root/(name+'.json')
        fit(json.loads(p.read_text()),p)
