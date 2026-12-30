"""Iterated naming games with transmission through the public string only."""
from words95 import *

class Dialect:
    def __init__(self):
        self.tree=[]
        self.options={}
        self.stats={}
        self.fitness={}
        self.usage={}
        self.nodes={}
        self.base=np.zeros(5)

    def decode(self,signals):
        # The receiver has only strings and feedback from previous games.
        prior=(self.base[:4]+1)/(self.base[4]+2)
        return np.array([(self.stats.get(s,np.zeros(5))[:4]+12*prior)/
                         (self.stats.get(s,np.zeros(5))[4]+12) for s in signals])

    def select(self,x,i):
        k=route(evidence95(x,i),self.tree)
        return [self.options[int(z)][0] for z in k]

    def teach(self,x,i,day,forge,gen,bank,used):
        e=evidence95(x,i)
        y=target(x,i,day)
        grow(e,y,self.tree)
        leaf=route(e,self.tree)
        before={k:v[0] for k,v in self.options.items()}
        old=[bank[s] for s in before.values()]
        self.options={}
        for k in np.unique(leaf):
            k=int(k)
            part=y[leaf==k]
            parent=next((node for node,_,_,l,r in self.tree if k in (l,r)),None)
            inherited=before.get(k,before.get(parent))
            proposals=[]
            if inherited: proposals.append(inherited)
            delta=part.mean(0)-y.mean(0)
            if abs(delta).max()<.01: delta=part.mean(0)-.5
            for _ in range(4):
                form=forge.invent(delta,day,old,used)
                if not form: continue
                s=form['text']
                if s in bank: continue
                bank[s]=dict(id=len(bank),gen=gen,**form)
                used.update(t['head'] for t in form['trace'] if t['pos'] in ('NN','VBD'))
                proposals.append(s)
            assert proposals
            self.options[k]=proposals
        # Simultaneous batches. Credit is improvement over the listener's
        # unconditional forecast, measured before revealing the next evidence.
        for batch in np.array_split(forge.np_rng.permutation(len(x)),32):
            for k,opts in self.options.items():
                r=batch[leaf[batch]==k]
                if not len(r): continue
                score=np.array([self.fitness.get(s,0) for s in opts])
                prob=softmax((score*12)[None,:])[0]
                choices=forge.np_rng.choice(len(opts),len(r),p=.7*prob+.3/len(opts))
                prior=(self.base[:4]+1)/(self.base[4]+2)
                forecasts=self.decode(opts)
                for j,s in enumerate(opts):
                    z=y[r[choices==j]]
                    if not len(z): continue
                    benefit=(((z-prior)**2-(z-forecasts[j])**2).sum(1)).mean()
                    count=self.usage.get(s,0)
                    rate=len(z)/(min(count,256)+len(z))
                    self.fitness[s]=(1-rate)*self.fitness.get(s,0)+rate*benefit
                    self.usage[s]=count+len(z)
                    self.stats.setdefault(s,np.zeros(5))[:] += np.r_[z.sum(0),len(z)]
            self.base+=np.r_[y[batch].sum(0),len(batch)]
        for opts in self.options.values():
            opts.sort(key=lambda s:self.fitness.get(s,0),reverse=True)

def train95(m,path):
    forge=Forge(m)
    forge.np_rng=np.random.default_rng(95)
    data=np.load(path/'train.npz')['rows'][:,3:].astype(int)
    languages=[Dialect() for _ in range(4)]
    bank={}
    history=[]
    used=Counter()
    for gen,block in enumerate(np.split(data,8),1):
        for j,d in enumerate(languages):
            d.teach(block,j%2,j//2,forge,gen,bank,used)
        active={v[0] for d in languages for v in d.options.values()}
        report=dict(generation=gen,types=len(active),concepts=sum(len(d.options) for d in languages),
                    coined=len(bank),recombined=sum(bool(bank[s]['parents']) for s in active))
        history.append(report)
        print(report,flush=True)
        def export(d):
            return dict(tree=d.tree,options=d.options,base=d.base.tolist(),fitness=d.fitness,
                        stats={k:v.tolist() for k,v in d.stats.items()},usage=d.usage)
        artifact=dict(languages=list(map(export,languages)),bank=bank,history=history)
        (path/f'idiom{gen}.json').write_text(json.dumps(artifact,sort_keys=True))

def load95(path):
    a=json.loads(path.read_text())
    languages=[]
    for data in a['languages']:
        d=Dialect()
        vars(d).update(data)
        d.options={int(k):v for k,v in d.options.items()}
        d.base=np.array(d.base)
        d.stats={k:np.array(v) for k,v in d.stats.items()}
        languages.append(d)
    return languages,a

if __name__=='__main__':
    base,path=map(Path,sys.argv[1:])
    train95(json.load(gzip.open(base/'tomorrow.gz')),path)
