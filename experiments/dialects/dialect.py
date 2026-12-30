"""Learn a factorized signalling language from the inherited lexicon."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'idiom'))
from speak95 import *
import itertools

def community(x,i):
    return x[:,9+3*i]

def factors(e,y):
    # Greedy residual fits on observable private attributes only.
    residual=y-y.mean(0)
    out=[]
    for _ in range(3):
        opts=[]
        for j in range(e.shape[1]):
            for t in np.unique(e[:,j])[:-1]:
                z=e[:,j]>t
                if min(z.sum(),(~z).sum())<64: continue
                axis=z-z.mean()
                coef=axis@residual/(axis@axis)
                opts.append((float(coef@coef*(axis@axis)),j,int(t),coef))
        _,k,t,coef=max(opts,key=lambda v:v[0])
        z=e[:,k]>t
        residual-=(z-z.mean())[:,None]*coef
        out.append((k,t,coef))
    return out

def encode(e,axes):
    return sum((e[:,k]>t).astype(int)<<j for j,(k,t,_) in enumerate(axes))

def design(tokens,size,bag=False):
    x=np.zeros((len(tokens),size*(1 if bag else 3)))
    for j in range(3):
        x[np.arange(len(x)),tokens[:,j]+(0 if bag else size*j)]+=1
    return x

def holdout(t):
    # Stable across generations and dialects, independent of labels.
    return (t[...,0]+3*t[...,1]+7*t[...,2])%5==0

def decode(d,t,bag=False):
    w=d['bag' if bag else 'coef']
    size=len(w)//(1 if bag else 3)
    y=np.broadcast_to(d['bias'],(len(t),4)).copy()
    for j in range(3): y+=w[t[:,j]+(0 if bag else size*j)]
    return y.clip(0,1)

def fit_listener(t,y,size,parent):
    d={'bias':y.mean(0)}
    for bag,key in [(False,'coef'),(True,'bag')]:
        x=design(t,size,bag)
        previous=parent[key] if parent else np.zeros((x.shape[1],4))
        # Shrink towards the inherited interpretation. Unheard words decay.
        d[key]=np.linalg.solve(x.T@x+32*np.eye(x.shape[1]),x.T@(y-d['bias'])+26*previous)
    return d

def lexicon(forge,bank):
    # Reuse inherited lexical items, never retrieve a full expression.
    nouns={n[0] for f in bank.values() for n in f['nouns'].values()}
    verbs={f['verb'] for f in bank.values()}-nouns
    vocab=sorted(nouns|verbs)
    affin=np.array([[forge.sim(w,a)+forge.m['symbols'].get(a,{}).get(w,0)
                     for pair in ANCHORS for a in pair] for w in vocab])
    return vocab,np.array([w in verbs for w in vocab]),affin

def birth(x,j,parent,lex,rng):
    i,day=j%2,j//2
    e=evidence95(x,i)
    y=target(x,i,day)
    axes=factors(e,y)
    vocab,verb,affin=lex
    words=np.empty((3,2,3),int)
    # Compete on semantic affinity, local usage and transmission noise.
    for role,(_,_,coef) in enumerate(axes):
        scores=affin[:,day*8:day*8+8].reshape(len(vocab),4,2)
        related=(scores[:,:,1]-scores[:,:,0])@coef
        for bit in range(2):
            score=related*(2*bit-1)/(np.abs(coef).sum()+.01)
            score+=rng.gumbel(size=len(vocab))*.095
            if parent:
                inherited=parent['words'][role,bit]
                score[inherited]+=.36
                score+=(parent['coef'].reshape(3,len(vocab),4)[role]@coef)*(2*bit-1)*.4
            score[verb!=(role==1)]=-np.inf
            if bit: score[words[role,0]]=-np.inf
            words[role,bit]=np.argsort(-score)[:3]
    # All combinations of synonyms except permanently reserved triples.
    codes=encode(e,axes)
    t=np.zeros((len(x),3),int)
    options=[]
    for k in range(8):
        triples=np.array(list(itertools.product(*(words[r,(k>>r)&1] for r in range(3)))))
        triples=triples[triples[:,0]!=triples[:,2]]
        pool=triples[~holdout(triples)]
        assert len(pool)
        r=np.flatnonzero(codes==k)
        t[r]=pool[rng.integers(len(pool),size=len(r))]
        options.append(pool)
    d=fit_listener(t,y,len(vocab),parent)
    d.update(axes=axes,words=words,seen=np.unique(t,axis=0))
    # Speakers learn which synonym combination communicates the local target.
    forms=[]
    for k,pool in enumerate(options):
        r=codes==k
        goal=y[r].mean(0) if r.any() else y.mean(0)
        error=((decode(d,pool)-goal)**2).mean(1)
        forms.append(pool[error.argmin()])
    d['forms']=np.array(forms)
    return d

def serial(d):
    return {k:(np.array([[a,b,*c] for a,b,c in v]).tolist() if k=='axes' else v.tolist()) for k,v in d.items()}

def load96(path,g):
    a=json.loads((path/f'dialect{g}.json').read_text())
    ds=[]
    for v in a['models']:
        d={k:np.array(x) for k,x in v.items() if k!='axes'}
        d['axes']=[(int(j),int(t),np.array(c)) for j,t,*c in v['axes']]
        ds.append(d)
    return a['vocab'],ds

def communicate(ds,x,local=False):
    t=np.empty((4,len(x),3),int)
    delta=np.empty((4,len(x),4))
    for j in range(4):
        i=j%2
        for c in range(2):
            r=community(x,i)==c
            d=ds[2*j+c]
            t[j,r]=d['forms'][encode(evidence95(x[r],i),d['axes'])]
        for c in range(2):
            # The listener interprets the public words in their own dialect.
            r=community(x,i if local else 1-i)==c
            d=ds[2*j+c]
            delta[j,r]=decode(d,t[j,r])-d['bias']
    return t,delta

def train(m,path):
    data=np.load(path/'train.npz')['rows'][:,3:].astype(int)
    forge=Forge(m)
    lex=lexicon(forge,json.loads((path/'idiom8.json').read_text())['bank'])
    rng=np.random.default_rng(96)
    ds=[None]*8
    a,ids=arena(m,data[:,:13])
    minds=restore_minds(path/'mind95-8.npz')
    w=np.load(path/'listen8.npy')
    for gen,block in enumerate(np.split(np.arange(len(data)),8),1):
        x=data[block]
        ds=[birth(x[community(x,j%2)==c],j,ds[2*j+c],lex,rng) for j in range(4) for c in range(2)]
        (path/f'dialect{gen}.json').write_text(json.dumps(dict(vocab=lex[0],models=list(map(serial,ds)))))
        rng.shuffle(block)
        _,delta=communicate(ds,data[block])
        for r in np.split(np.arange(len(block)),64):
            batch=block[r]
            player=Conversation(minds,data[batch,:13],delta[:,r],w)
            gain,_,_,state=a.play(ids[batch],rng,adapter=player,collect=False)
            player.update(gain,state)
        save(path/f'mind{gen}.npz',minds)
        np.save(path/f'listener{gen}.npy',w)
        print(gen,len(block),flush=True)

if __name__=='__main__':
    base,path=map(Path,sys.argv[1:])
    train(json.load(gzip.open(base/'tomorrow.gz')),path)
