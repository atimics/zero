"""Population search over sparse linear line selectors and independent pairwise critics."""
from language import TOPICS, five, banned
from collections import Counter
from pathlib import Path
import math, gzip, sys, json, random

CHECK=(1,10,50,100)
LEX={k:set(v.split()) for k,v in TOPICS.items()}
WEAK=set('a an the i you he me my in we as she at who o to thou and of for that no it thy is with his her be so but'.split())


def topics(w):
    return {k for k,v in LEX.items() if not v.isdisjoint(w)}


def plan(row,prior):
    # Earlier discovery identifies pivotal actions. Prefer the same actors across a scene.
    changed=set(map(tuple,row['changed']))
    out=[]
    for g in range(4):
        events=[e for e in row['events'] if (e['year']-1)//25==g]
        def drama(e):
            key=(e['year'],e['actor'],e['target'],e['kind'])
            return (5*(key in changed)+2*(e.get('former') is not None)
                    +int(e.get('dispute',0)>0)-math.log(prior[e['kind']]+1))
        choices=[(drama(a)+drama(b)+1.4*bool({a['actor'],a['target']}&{b['actor'],b['target']}),
                  i,j) for i,a in enumerate(events) for j,b in enumerate(events) if i<j and
                  a['kind']!=b['kind'] and a['year']<b['year']]
        _,i,j=max(choices)
        for e in (events[i],events[j]):
            out.append((e['kind'],e['year'],e['actor']))
    return out


def line_info(w,m,s):
    w=tuple(w)
    content=set(w)-WEAK
    return w,topics(w),content,m,s


def poem(plan,weights,seed,mem):
    rng=random.Random(seed)
    result=[]
    tail=()
    used=set()
    for kind,year,actor in plan:
        best=-1e20
        winner=None
        for rank in rng.sample(range(len(BANK[kind])),36):
            entry=BANK[kind][rank]
            w,keys,content,m,s=entry
            if w in used: continue
            overlap=len(content.intersection(result[-1][2])) if result else 0
            x=(m,s,1-rank/350,int(w[-1] in LEX[kind]),int(w[0] in ('i','my','you','come','we')),
               int(overlap==1),-int(overlap>1),-math.log1p(mem[w]),-int(any(w[:2]==t[:2] for t in used)))
            score=sum(a*b for a,b in zip(weights,x))+.35*rng.random()
            if score>best and FORBID.isdisjoint(five(tail+w)):
                best,winner=score,entry
        if winner is None: raise RuntimeError('no line available')
        result.append(winner)
        used.add(winner[0])
        tail=winner[0][-4:]
    return result


def features(lines,plan,mem):
    n=len(lines)
    matches=sum(x[0] in e[1] for e,x in zip(lines,plan))/n
    rhythm=sum(e[3] for e in lines)/n
    support=sum(e[4] for e in lines)/n
    phrases=sum(e[0][:3] in STARTS for e in lines)/n
    fresh=sum(1/(1+mem[e[0]]) for e in lines)/n
    breadth=len({e[0][-1] for e in lines})/n
    echo=sum(len(a[2]&b[2])==1 for a,b in zip(lines,lines[1:]))/(n-1)
    return (matches,rhythm,support,phrases,fresh,breadth,echo,len(set(e[0] for e in lines))/n)


def corrupt(lines,plan,mem):
    # Never learn from the held-out worlds. Negative controls destroy order, context or diversity.
    variants=[(lines,plan[3:]+plan[:3]),(lines[:4]*2,plan),
              ([(w[::-1],k,c,m,s) for w,k,c,m,s in lines],plan)]
    return [features(x,y,mem) for x,y in variants]


def dot(a,b): return sum(x*y for x,y in zip(a,b))


def mutate(w,rng):
    return [max(.02,min(4,v+rng.gauss(0,.24))) for v in w]


def textify(entry):
    w=entry[0]
    s=' '.join('I' if t=='i' else t for t in w)
    return s[0].upper()+s[1:]+('?' if w[0] in ('who','what','why','how','where','when') else '.')


def run(path):
    global BANK,FORBID,STARTS
    FORBID=banned()
    BANK={k:[line_info(*v) for v in vs] for k,vs in json.load(gzip.open(path/'bank.gz','rt')).items()}
    STARTS={l[0][:3] for group in BANK.values() for l in group}
    rows=[json.loads(l) for l in (path/'histories.jsonl').open()]
    assert [(r['case'],r['arm']) for r in rows]==[(c,a) for c in range(500) for a in range(2)]
    assert not {r['native'] for r in rows[:800]} & {r['native'] for r in rows[800:]}
    prior=Counter(e['kind'] for r in rows[:800] for e in r['events'])
    plans=[plan(r,prior) for r in rows]
    memory=Counter()
    rng=random.Random(311)
    poets=[[rng.random() for _ in range(9)] for _ in range(10)]
    critics=[[rng.random() for _ in range(8)] for _ in range(10)]
    hall={}
    order=rng.sample(range(800),800)
    checkpoints={}
    with (path/'works.jsonl').open('w') as stream:
        for gen in range(1,101):
            chosen=[order[((gen-1)*10+i)%800] for i in range(10)]
            pop=[]
            tests=[]
            for p,weights in enumerate(poets):
                batch=[]
                for j in chosen:
                    lines=poem(plans[j],weights,gen*10000+j,memory)
                    feat=features(lines,plans[j],memory)
                    record=dict(gen=gen,poet=p,case=j//2,arm=j%2,events=plans[j],lines=list(map(textify,lines)))
                    print(json.dumps(record),file=stream)
                    batch.append((feat,lines,record))
                    tests.append((feat,corrupt(lines,plans[j],memory)))
                pop.append(batch)
            def accuracy(w):
                z=sum(w)
                return sum(min(.15,(dot(w,v)-dot(w,b))/z) for v,bad in tests for b in bad)
            judges=sorted(critics,key=accuracy,reverse=True)[:3]
            # Reserve a fixed share of fitness for prosody, support and motif adherence.
            def grade(f):
                return .55*sum(dot(w,f)/sum(w) for w in judges)/3+.45*dot(f,(.2,.17,.2,.05,.16,.06,.12,.04))
            winners=sorted(range(10),key=lambda i:sum(grade(x[0]) for x in pop[i]),reverse=True)
            elite=[poets[i] for i in winners[:3]]
            if gen in CHECK:
                checkpoints[gen]=dict(poet=elite[0],critic=judges[0],index=winners[0])
            for batch in pop:
                for feat,lines,record in batch:
                    key=(record['events'][-1][0],int(feat[6]*7),int(feat[1]*4))
                    if key not in hall or hall[key][0]<grade(feat):
                        hall[key]=(grade(feat),record)
                    memory.update(e[0] for e in lines)
            poets=elite+[mutate(rng.choice(elite),rng) for _ in range(7)]
            critics=judges+[mutate(rng.choice(judges),rng) for _ in range(7)]
    (path/'archive.json').write_text(json.dumps(list(hall.values())))
    (path/'memory.json').write_text(json.dumps({' '.join(k):v for k,v in memory.items()}))
    (path/'weights.json').write_text(json.dumps(dict(checkpoints=checkpoints,prior=prior),indent=2))
    audit={}
    samples=[]
    with (path/'heldout.jsonl').open('w') as f:
        for gen,c in checkpoints.items():
            endings=Counter()
            unique=Counter()
            aligned=shuffled=overlap=0
            for j in range(800,1000):
                lines=poem(plans[j],c['poet'],90210+j,Counter())
                verse=list(map(textify,lines))
                rec=dict(gen=gen,case=j//2,arm=j%2,events=plans[j],lines=verse)
                print(json.dumps(rec),file=f)
                if j==801: samples.append(rec)
                endings[verse[-1]]+=1
                unique.update(verse)
                aligned+=sum(e[0] in x[1] for e,x in zip(plans[j],lines))
                shuffled+=sum(e[0] in x[1] for e,x in zip(plans[800+(j-800+73)%200],lines))
                overlap+=sum(w in FORBID for w in five([t for x in lines for t in x[0]]))
            audit[gen]=dict(endings=len(endings),top=max(endings.values()),distinct=len(unique),
                            matched=aligned,shuffled=shuffled,copied=overlap)
    (path/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (path/'samples.json').write_text(json.dumps(samples,indent=2)+'\n')
    print(audit)


if __name__=='__main__': run(Path(sys.argv[1]))
