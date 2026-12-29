"""Sparse ZERO experts over native paired lives. Runs with Python 3.11+."""
import json, math, sys
from pathlib import Path
from collections import Counter, defaultdict, namedtuple
from itertools import groupby

Row=namedtuple('Row','seed arm day side id name age town war hunger stress love trust duty fear regret jealous silence secret vow last scar memory action newtrust newlove newvow newmemory newstress freedom')
ACT=['wait','write','confess','vow','burn','mend']
FOOD=['steady','rise','fall']
TEST=42600


def read(root):
    for path in sorted(root.glob('*.tsv'),key=lambda p:int(p.stem)):
        with path.open() as f:
            for line in f:
                yield Row(*(v if i in (5,7) else int(v) for i,v in enumerate(line.strip().split('\t'))))


def stories(root):
    for seed,group in groupby(read(root),lambda x:x.seed):
        g=list(group)
        arms=[]
        for arm in (0,1):
            pair=[[r for r in g if r.arm==arm and r.side==i] for i in (0,1)]
            assert 0<len(pair[0])==len(pair[1])<=26
            for chain in pair:
                for i,r in enumerate(chain):
                    assert r.day==1+14*i and r.id==chain[0].id and r.age>=18
                    if i:
                        prev=chain[i-1]
                        assert (r.love,r.trust,r.memory,r.vow)==(prev.newlove,prev.newtrust,prev.newmemory,prev.newvow)
            arms.append(pair)
        for a,b in zip(*arms):
            assert a[0][2:8]+a[0][9:23]==b[0][2:8]+b[0][9:23] and a[0].freedom==b[0].freedom
        yield seed,arms


def contexts(x):
    s=''
    yield s
    for v in x:
        s+='.'+str(v)
        yield s


def update(t,x,target,n):
    for k in contexts(x):
        t.setdefault(k,[0]*n)[target]+=1


def probs(t,x):
    p=[1/len(t[''])]*len(t[''])
    for k in contexts(x):
        counts=t.get(k)
        if counts is None: break
        z=sum(counts)+10
        p=[(c+10*a)/z for c,a in zip(counts,p)]
    return p


def best(p):
    return p.index(max(p))


def world(r,previous):
    return (int(r.hunger>0),r.town,r.war,r.day//28,min(8,r.hunger//4),
            int(r.hunger>previous.hunger),r.hunger//2)


def character(r):
    # Only the focal character's knowledge before acting.
    return (r.war,(r.love+r.trust)//20,r.secret,r.vow,r.scar,r.duty//15,r.freedom//20,
            r.fear//15,r.jealous//10,r.last,r.trust//10,r.stress//15,r.hunger//10,r.regret//10)


def drama(r,other,p,q):
    # After the exchange. Surprise is computed against each private forecast.
    surprise=-math.log2(max(1e-12,p[r.action]*q[other.action]))
    return (r.action,other.action,r.day//56,
            r.war,int(surprise),r.newtrust//20,r.day//14)


def observations(pair):
    for chain in pair:
        for j,r in enumerate(chain[:-1]):
            h=chain[j+1].hunger
            yield 'world',world(r,chain[max(0,j-1)]),int(h>r.hunger)+2*int(h<r.hunger),3
        for r in chain:
            yield 'character',character(r),r.action,len(ACT)


def shots(model,pair):
    for a,b in zip(*pair):
        p,q=[probs(model['character'],character(r)) for r in (a,b)]
        yield a,b,p,q,drama(a,b,p,q),drama(b,a,q,p)


def fit(root):
    model={k:{} for k in ['world','character','dramaturge']}
    for seed,arms in stories(root):
        if seed>=TEST: break
        for pair in arms:
            for task,x,y,n in observations(pair):
                update(model[task],x,y,n)
    for seed,arms in stories(root):
        if seed>=TEST: break
        for pair in arms:
            if len(pair[0])!=26: continue
            for a,b,p,q,x,y in shots(model,pair):
                for context,chain in zip((x,y),pair):
                    update(model['dramaturge'],context,int(a.day==chain[-1].newmemory),2)
    return model


def evaluate(root,model):
    scores=defaultdict(Counter)
    lives=defaultdict(Counter)
    examples=[]
    seen=set()
    total=Counter()
    for seed,arms in stories(root):
        assert seed not in seen
        seen.add(seed)
        for arm,pair in enumerate(arms):
            total['decisions']+=2*len(pair[0])
            total['censored']+=len(pair[0])<26
        if seed<TEST: continue
        for arm,pair in enumerate(arms):
            for task,x,y,n in observations(pair):
                t=model[task]
                p=probs(t,x)
                m=scores[task]
                m['n']+=1
                m['correct']+=best(p)==y
                m['majority']+=best(t[''])==y
                m['bits']-=math.log2(p[y])
                if task=='character':
                    m['nonroutine']+=y>=2
                    m['nonroutine_hits']+=y>=2 and best(p)==y
            if len(pair[0])<26: continue
            info=list(shots(model,pair))
            for side,chain in enumerate(pair):
                truth=chain[-1].newmemory
                if not truth: continue
                ranks=[probs(model['dramaturge'],s[4+side])[1] for s in info]
                m=scores['dramaturge']
                m['n']+=1
                m['correct']+=chain[best(ranks)].day==truth
                m['last']+=chain[-1].day==truth
                m['last_unusual']+=max((r.day for r,t in zip(chain,pair[1-side]) if max(r.action,t.action)>=2),default=351)==truth
            z=lives[['peace','war'][arm]]
            z['complete']+=1
            z['mutual_vows']+=all(c[-1].newvow for c in pair)
            for k,i in [('burned',4),('mended',5),('confessed',2)]:
                z[k]+=any(r.action==i for c in pair for r in c)
        if min(len(pair[0]) for pair in arms)<26: continue
        if all(c[-1].newvow for c in arms[0]) and not all(c[-1].newvow for c in arms[1]):
            for side,c in enumerate(arms[1]):
                acts=[r.action for r in c]
                if 4 in acts and 5 in acts and 1 in acts[:acts.index(4)]:
                    examples.append((seed,side,arms))
                    break
    assert seen==set(range(41000,43048))
    return dict(counts=total,tests=scores,endings=lives,matching=len(examples),
                trained={k:sum(v['']) for k,v in model.items()}),examples


def stage(model,example):
    seed,side,arms=example
    scenes=[]
    for pair in arms:
        seq=[]
        for j,s in enumerate(shots(model,pair)):
            r,o=s[side],s[1-side]
            fp=probs(model['world'],world(r,pair[side][max(0,j-1)]))
            seq.append(dict(day=r.day,war=r.war,forecast=ACT[best(s[2+side])],
                probability=max(s[2+side]),hunger=r.hunger,food_forecast=FOOD[best(fp)],
                action=ACT[r.action],partner_action=ACT[o.action],trust=r.newtrust,
                love=r.newlove,regret_before=r.regret,vow=r.newvow,partner_vow=o.newvow,
                salience=probs(model['dramaturge'],s[4+side])[1],memory=r.newmemory))
        scenes.append(dict(turn=max(seq,key=lambda x:x['salience'])['day'],history=seq))
    a,b=arms[0][side][0],arms[0][1-side][0]
    return dict(seed=seed,speaker=a.name,home=a.town,partner=b.name,across=b.town,arms=scenes)


if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    model=fit(root)
    result,examples=evaluate(root,model)
    print(result)
    (out/'minds.json').write_text(json.dumps(model,separators=(',',':')))
    (out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'play.json').write_text(json.dumps(stage(model,examples[0]),indent=2)+'\n')
