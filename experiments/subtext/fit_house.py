from house import *
from random import Random
import numpy as np

def sample(rows,m):
    rng=Random(86)
    x=[]
    y=[]
    for row in rows:
        for branch in BRANCHES:
            pairs=defaultdict(list)
            for e in row[branch]:
                if e['kind'] not in ('war','legacy'):
                    pairs[tuple(sorted((e['actor'],e['target'])))].append(visible(e))
            for seq in pairs.values():
                h=House()
                minds=defaultdict(Mind)
                reader=next(e['target'] for e in seq if e['kind']=='letter')
                for e in seq:
                    advance(minds,e,m['affect']['means'])
                    h.observe(e['kind'])
                    d=minds[reader].level
                    opts=list(h.options())
                    j=simulate(d,h,opts,rng)
                    x.append([features(d,h,a) for a in opts])
                    y.append(j)
                    h.apply(opts[j])
    n=len(y)
    width=max(map(len,x))
    matrix=np.zeros((n,width,39),dtype='f')
    mask=np.full((n,width),-1e5,dtype='f')
    for i,v in enumerate(x):
        matrix[i,:len(v)]=v
        mask[i,:len(v)]=0
    return matrix,mask,np.array(y)


def fit(data,context):
    x,mask,y=data
    w=np.zeros(39,dtype='f')
    rng=np.random.default_rng(86)
    for _ in range(4):
        for ids in np.array_split(rng.permutation(len(y)),max(1,len(y)//256)):
            z=x[ids]
            p=np.exp(z@w+mask[ids])
            p/=p.sum(axis=1,keepdims=True)
            p[np.arange(len(ids)),y[ids]]-=1
            w-=.65*np.einsum('ij,ijk->k',p,z)/len(ids)
            if not context: w[:36].reshape(6,6)[:,1:]=0
    return w

if __name__=='__main__':
    path,base,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    m=json.load(gzip.open(base/'unsaid.gz'))
    rows=list(map(json.loads,path.open()))
    train=[r for r in rows if r['case']<400]
    test=[r for r in rows if r['case']>=400]
    assert {r['native'] for r in train}.isdisjoint(r['native'] for r in test)
    data=sample(train,m)
    weights=[fit(data,t) for t in [False,True]]
    stats={'train':len(data[-1])}
    del data
    x,mask,y=sample(test,m)
    stats['test']=len(y)
    for label,w in zip(['routine','affect'],weights):
        p=np.exp(x@w+mask)
        p/=p.sum(axis=1,keepdims=True)
        stats[label]=dict(accuracy=float((p.argmax(1)==y).mean()),
                         logloss=float(-np.log(p[np.arange(len(y)),y]).mean()))
    print(stats,flush=True)
    (out/'metrics.json').write_text(json.dumps(stats,indent=2)+'\n')
    m['domestic']=weights[-1].tolist()
    with gzip.open(out/'house.gz','wt') as f: json.dump(m,f)
