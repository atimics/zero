"""A pair of unframed lines made entirely from learned four-word edges."""
from collections import defaultdict
import math
from poet import paths,tokens,five

LIGHT='love heart kiss joy bride peace garden ring faith heart vow spring letter hand words dawn light flowers life bed heaven home'.split()
DARK='war arms blood grave fire death sword fear dust night tears sleep cold ashes stone smoke pain silence earth grief loss'.split()


def learn(edges,banned):
    # The same opening must support two distinct cadences.
    bank=defaultdict(lambda:[[],[]])
    for w,n in paths(edges,banned,set(LIGHT+DARK)):
        if len(w)!=6 or len(set(w))<6: continue
        if w[0] not in 'i my thou thy you we come give take let but love o she he and now when why what'.split(): continue
        if w[-1] in LIGHT: bank[w[:4]][0].append((w,n))
        elif w[-1] in DARK: bank[w[:4]][1].append((w,n))
    return [(a,b,n*m) for arows,brows in bank.values() for a,n in arows for b,m in brows]


def chant(v,pool):
    def fmt(w):
        s=' '.join('I' if t=='i' else t for t in w)
        return s[0].upper()+s[1:]+('?' if w[0] in ('what','why') else '.')
    ranked=[]
    for a,b,n in pool:
        if not v.banned.isdisjoint(five(v.tail+list(a+b))): continue
        reward=.9*(a[4]==b[4])+.24*math.log(n)+.65*(a[0]=='i')
        noise=-.36*math.log(-math.log(max(1e-12,v.rng.random())))
        ranked.append((v.score(list(a))+v.score(list(b))+reward+noise,a,b))
    _,a,b=max(ranked)
    return [fmt(a),fmt(b)]
