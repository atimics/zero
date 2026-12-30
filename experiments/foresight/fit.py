from game import *
import numpy as np

def fit(counts,rounds=240):
    pairs=list(counts)
    chance=np.array(list(counts.values()),float)
    chance/=chance.sum()
    types=[sorted(set(p[i] for p in pairs)) for i in range(2)]
    ids=[np.array([types[i].index(p[i]) for p in pairs]) for i in range(2)]
    regrets={}
    avg={}
    terminals={}
    def visit(h,reach):
        acts=legal(h)
        if not acts:
            if h not in terminals: terminals[h]=np.array([payoff(h,p) for p in pairs])
            return terminals[h]
        i=len(h)%2
        if h not in regrets:
            regrets[h]=np.zeros((len(types[i]),len(acts)))
            avg[h]=np.zeros_like(regrets[h])
        r=regrets[h].clip(min=0)
        z=r.sum(axis=1,keepdims=True)
        policy=r/np.where(z==0,1,z)
        policy[z[:,0]==0]=1/len(acts)
        probs=policy[ids[i]]
        values=[]
        for j,a in enumerate(acts):
            child=list(reach)
            child[i]=child[i]*probs[:,j]
            values.append(visit(h+(a,),child))
        values=np.stack(values,axis=1)
        mean=(probs[:,:,None]*values).sum(axis=1)
        # Counterfactual updates aggregate over all compatible hidden cards.
        diff=values[:,:,i]-mean[:,i,None]
        np.add.at(regrets[h],ids[i],(chance*reach[1-i])[:,None]*diff)
        np.add.at(avg[h],ids[i],(chance*reach[i])[:,None]*probs)
        return mean
    for _ in range(rounds): visit((),[np.ones(len(pairs))]*2)
    return dict(rounds=rounds,types=types,pairs=pairs,counts=list(counts.values()),
                policy={encode(h):(v/v.sum(axis=1,keepdims=True)).tolist() for h,v in avg.items()})

if __name__=='__main__':
    path,base,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    m=json.load(gzip.open(base/'stakes.gz'))
    rows=list(map(json.loads,path.open()))
    tr=[r for r in rows if r['case']<400]
    te=[r for r in rows if r['case']>=400]
    assert {r['native'] for r in tr}.isdisjoint(r['native'] for r in te)
    counts=Counter(deals(tr,m))
    m['plans']=fit(counts)
    test=Counter(deals(te,m))
    stats=dict(training=sum(counts.values()),test=sum(test.values()),rounds=m['plans']['rounds'],
               nodes=len(m['plans']['policy']),types=list(map(len,m['plans']['types'])))
    print(stats,flush=True)
    (out/'test.json').write_text(json.dumps(list(test.items())))
    with gzip.open(out/'plans.gz','wt') as f: json.dump(m,f)
