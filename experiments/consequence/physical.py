"""Toy physical observations. Single-word measurement labels, no sentences."""
import random
from collections import defaultdict


def observations(n=12000):
    rng=random.Random(83)
    for i in range(n):
        # Hearth with fuel and heat loss. Water absorbs heat.
        heat=rng.uniform(.2,.95)
        fuel=rng.random()
        water=rng.random()
        after=min(1,max(0,heat+.75*fuel-.24*heat-.7*water))
        d=after-heat
        label=('died' if after==0 else 'faded' if d<-.09 else
               'flared' if d>.24 else 'grew' if d>.09 else 'burned')
        yield 'hearth','flame',label,d
        # Reservoir mass balance with random inflow, drainage and saturation.
        level=rng.uniform(.2,.95)
        supply=rng.random()*.8
        drain=rng.random()*.8
        final=min(1,max(0,level+supply-drain))
        d=final-level
        label=('vanished' if final==0 else 'fell' if d<-.09 else
               'overflowed' if final==1 and d>.09 else 'rose' if d>.09 else 'remained')
        yield 'river','water',label,d


def fit():
    groups=defaultdict(list)
    for domain,noun,verb,delta in observations():
        groups[domain,noun,verb].append(delta)
    return [dict(domain=k[0],noun=k[1],verb=k[2],delta=sum(v)/len(v),n=len(v))
            for k,v in groups.items()]
