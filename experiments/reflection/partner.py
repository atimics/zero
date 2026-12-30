"""Retain alternative partners. Pick their mix by recent public outcome errors."""
from audit94 import *

class Partner(Mind):
    def __init__(self,current,earlier):
        # Keep the final speech policy fixed. Learn a mixture for custody.
        self.__dict__.update({k:np.copy(v) if isinstance(v,np.ndarray) else v for k,v in vars(current).items()})
        self.experts=(current,earlier)
        self.cost=np.zeros(2)

    def mix(self):
        return softmax(-self.cost[None,:])[0]

    def forecast(self,*args):
        p,cache=self.experts[0].forecast(*args)
        alt=replay(self.experts[1],cache)
        return np.column_stack((p,alt))@self.mix(),cache

    def learn(self,cache,y):
        self.observe(cache,y)

    def observe(self,cache,y):
        # No partner IDs. Forget old errors as the partner changes.
        predictions=np.stack([replay(x,cache) for x in self.experts])
        self.cost=.5*self.cost+32*((predictions-y)**2).mean(1)

def rollout(a,ids,data,batch,minds,mode,rng):
    player=Reflection(minds,data[batch],mode)
    _,_,_,state=a.play(ids[batch],rng,adapter=player,collect=False)
    for i,r,p,cache in player.forecasts:
        yield i,cache,state[2][1-i,r]

def adapt(m,path):
    data=rows(path/'calibrate.npz')
    a,ids=arena(m,data)
    rng=np.random.default_rng(9494)
    groups=np.split(np.arange(len(ids)),64)
    old=[Mind(),Mind()]
    current=restore_minds(path/'gen8.npz')
    for batch in groups[:48]:
        for i,cache,y in rollout(a,ids,data,batch,old,'frozen',rng):
            old[i].learn(cache,y)
    save(path/'earlier.npz',old)
    heads=[Partner(x,y) for x,y in zip(current,old)]
    routes=[]
    for start,size,mode in [(48,4,'adaptive'),(52,6,'frozen'),(58,6,'adaptive')]:
        for batch in groups[start:start+size]:
            for i,cache,y in rollout(a,ids,data,batch,current,mode,rng):
                heads[i].observe(cache,y)
        routes.append(dict(policy=mode,cost=[h.cost.tolist() for h in heads],
                           current_weight=[float(h.mix()[0]) for h in heads]))
    return routes

def load_partner(path,route):
    heads=[Partner(x,y) for x,y in zip(restore_minds(path/'gen8.npz'),restore_minds(path/'earlier.npz'))]
    for h,c in zip(heads,route['cost']): h.cost=np.array(c)
    return heads

def evaluate(m,path,routes):
    # Fresh case range. Score against identical public prefixes, no test feedback.
    data=rows(path/'transfer.npz')
    a,ids=arena(m,data)
    first=restore_minds(path/'gen1.npz')
    current=restore_minds(path/'gen8.npz')
    for route in routes:
        heads=load_partner(path,route)
        rng=np.random.default_rng(9495)
        scores=[[],[]]
        for batch in np.split(np.arange(len(ids)),64):
            for i,cache,y in rollout(a,ids,data,batch,current,route['policy'],rng):
                h=heads[i]
                ps=np.column_stack([replay(x,cache) for x in h.experts])
                preds=np.column_stack((replay(first[i],cache),ps,ps@h.mix()))
                scores[i].append((preds-y[:,None])**2)
        route['brier_gen1_gen8_earlier_mix']=[np.vstack(x).mean(0).tolist() for x in scores]
    return routes

if __name__=='__main__':
    # Checkpoint and routing data are fitted before any transfer scoring.
    base,path=map(Path,sys.argv[1:])
    m=json.load(gzip.open(base/'tomorrow.gz'))
    print(json.dumps(evaluate(m,path,adapt(m,path)),indent=2))
