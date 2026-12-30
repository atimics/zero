from game import *
from functools import lru_cache

class Planner:
    def __init__(self,p):
        self.p=p
        self.types=[[tuple(c) for c in side] for side in p['types']]
        self.pairs=[tuple(map(tuple,pair)) for pair in p['pairs']]

    @lru_cache(None)
    def closest(self,i,c):
        return min(self.types[i],key=lambda t:sum((u-v)**2 for u,v in zip(c,t)))

    @lru_cache(None)
    def policy(self,h,c):
        i=len(h)%2
        k=self.types[i].index(self.closest(i,c))
        return dict(zip(legal(h),self.p['policy'][encode(h)][k]))

    @lru_cache(None)
    def posterior(self,i,c,h):
        # Condition only on own information and public actions. Smooth rare types.
        weights=Counter({o:.05 for o in self.types[1-i]})
        for pair,n in zip(self.pairs,self.p['counts']):
            if pair[i]==self.closest(i,c): weights[pair[1-i]]+=n
        for j in range(1-i,len(h),2):
            for o in weights: weights[o]*=self.policy(h[:j],o)[h[j]]
        return {o:v/sum(weights.values()) for o,v in weights.items()}

    def forecast(self,h,c):
        i=1-len(h)%2
        return {a:sum(prob*self.policy(h,o)[a] for o,prob in self.posterior(i,c,h).items()) for a in legal(h)}

    @lru_cache(None)
    def continuation(self,h,pair):
        if not legal(h): return payoff(h,pair)
        v=[0.,0.]
        for a,p in self.policy(h,pair[len(h)%2]).items():
            child=self.continuation(h+(a,),pair)
            for i in (0,1): v[i]+=p*child[i]
        return v

    def imagine(self,h,c):
        i=len(h)%2
        post=self.posterior(i,c,h)
        values=Counter()
        for o,p in post.items():
            pair=(o,c) if i else (c,o)
            for a in legal(h):
                values[a]+=p*self.continuation(h+(a,),pair)[i]
        own=self.policy(h,c)
        return dict(strategy=own,continuation=dict(values),
                    other_claim_supported=sum(v*o[0] for o,v in post.items()),
                    other_under_pressure=sum(v*o[2] for o,v in post.items()),
                    action=max(own,key=own.get))

def evaluate(planner,test):
    totals=Counter()
    for pair,n in test:
        pair=tuple(map(tuple,pair))
        h=()
        while legal(h):
            i=len(h)%2
            action=planner.policy(h,pair[i])
            pred=planner.forecast(h,pair[1-i])
            base=Counter()
            for cards,count in zip(planner.pairs,planner.p['counts']):
                for a,p in planner.policy(h,cards[i]).items(): base[a]+=p*count
            z=sum(base.values())
            chosen=max(action,key=action.get)
            for label,prob in [('posterior',pred),('population',{a:v/z for a,v in base.items()})]:
                totals[label]+=n*sum((v-int(a==chosen))**2 for a,v in prob.items())
            totals['moves']+=n
            if chosen.startswith('claim') and not pair[i][0]: totals['bluffs']+=n
            h=h+(chosen,)
        totals['games']+=n
        totals[h[-1]]+=n
    for k in ('posterior','population'): totals[k]/=totals['moves']
    return totals

if __name__=='__main__':
    out=Path(sys.argv[1])
    p=json.load(gzip.open(out/'plans.gz'))['plans']
    stats=evaluate(Planner(p),json.loads((out/'test.json').read_text()))
    print(stats)
    (out/'metrics.json').write_text(json.dumps(stats,indent=2)+'\n')
