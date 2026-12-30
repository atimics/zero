from world import *
from random import Random
import numpy as np

def samples(rows,m):
    rng=Random(87)
    for row in rows:
        for branch in BRANCHES:
            events=row[branch]
            pairs=defaultdict(list)
            for e in events:
                if e['kind'] not in ('war','legacy'):
                    pairs[tuple(sorted([e['actor'],e['target']]))].append(visible(e))
            for seq in pairs.values():
                reader=next(e['target'] for e in seq if e['kind']=='letter')
                h=World(reader,seq[-1]['actor'],seq[0]['year'])
                minds=defaultdict(Mind)
                for e in seq+successors(events,h,seq[-1]['year']):
                    heir=e['kind']=='legacy'
                    if heir: h.inherit(e)
                    else:
                        h.event(e)
                        advance(minds,e,m['affect']['means'])
                    person=e['actor'] if heir else reader
                    opts=list(h.available(person))
                    if not opts: continue
                    d=minds[person].level
                    x=[vector(h,a,d,heir) for a in opts]
                    # Simulator policy: maintenance, familiarity, family archives.
                    drives=dict(invite=3*d['trust']+d['longing']-3*d['grief'],
                       avoid=4*d['resentment']+d['guilt']-d['trust'],
                       keep=2*d['longing']+2*d['grief'],seek=d['longing']+d['resentment'],
                       repair=4*d['guilt']+d['trust'],wait=3*d['grief']+d['longing'])
                    scores=[drives[a.motive]-2*v[36]-.35*v[37]+1.4*v[38]
                            -.6*v[39]+.5*v[40]+2*v[41]+1.2*v[42]+1.1*v[43]+.8*v[44]
                            for a,v in zip(opts,x)]
                    j=rng.choices(range(len(x)),weights=[math.exp(1.45*s) for s in scores])[0]
                    yield x,j,heir
                    h.use(opts[j],person)


def matrix(rows,m):
    data=list(samples(rows,m))
    n=len(data)
    width=max(len(x) for x,_,_ in data)
    X=np.zeros((n,width,47),dtype='f')
    mask=np.full((n,width),-1e5,dtype='f')
    for i,(x,_,_) in enumerate(data):
        X[i,:len(x)]=x
        mask[i,:len(x)]=0
    return X,mask,np.array([y for _,y,_ in data]),np.array([h for _,_,h in data])


def fit(data,width):
    x,mask,y,_=data
    w=np.zeros(47,dtype='f')
    rng=np.random.default_rng(87)
    for _ in range(5):
        for ids in np.array_split(rng.permutation(len(y)),max(1,len(y)//256)):
            z=x[ids]
            p=np.exp(z@w+mask[ids])
            p/=p.sum(axis=1,keepdims=True)
            p[np.arange(len(ids)),y[ids]]-=1
            w-=.65*np.einsum('ij,ijk->k',p,z)/len(ids)
            w[width:]=0
    return w

if __name__=='__main__':
    path,base,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    m=json.load(gzip.open(base/'house.gz'))
    rows=list(map(json.loads,path.open()))
    train=[r for r in rows if r['case']<400]
    test=[r for r in rows if r['case']>=400]
    assert {r['native'] for r in train}.isdisjoint(r['native'] for r in test)
    data=matrix(train,m)
    weights=[fit(data,w) for w in (39,47)]
    stats={'train':len(data[2]),'train_heir':int(data[3].sum())}
    del data
    x,mask,y,h=matrix(test,m)
    stats.update(test=len(y),test_heir=int(h.sum()))
    for label,w in zip(['base','world'],weights):
        p=np.exp(x@w+mask)
        p/=p.sum(axis=1,keepdims=True)
        ok=p.argmax(1)==y
        stats[label]=dict(accuracy=float(ok.mean()),heir=float(ok[h].mean()),
                         logloss=float(-np.log(p[np.arange(len(y)),y]).mean()))
    print(stats,flush=True)
    (out/'metrics.json').write_text(json.dumps(stats,indent=2)+'\n')
    m['physical']=weights[-1].tolist()
    with gzip.open(out/'world.gz','wt') as f: json.dump(m,f)
