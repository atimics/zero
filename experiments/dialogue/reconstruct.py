"""Induce artifact-conditioned estimates, with exact marginalization over withheld clues."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import json,math,gzip,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'witness'))
from history import ch,BRANCHES,inheritance,family,infer

OWN={'Mera':('location','paper','record'),'Corin':('cloth','damage')}
TOPICS=('doubt','punishment','mercy','affection')
def inspect(letter,cloak,report):
    return dict(location=letter['state'],paper=letter['mark'],record=report,
                cloth=cloak['mark'],damage=cloak['state'])

def samples(rows,m):
    for row in rows:
        for branch in BRANCHES:
            events=row[branch]
            pairs=defaultdict(list)
            for e in events:
                if e['kind'] not in ('war','legacy'):
                    pairs[tuple(sorted((e['actor'],e['target'])))].append(ch.visible(e))
            for seq in pairs.values():
                if seq[-1]['year']>=99: continue
                letter=next(e for e in seq if e['kind']=='letter')
                reader,writer=letter['target'],letter['actor']
                h=ch.World(reader,writer,seq[0]['year'])
                minds=defaultdict(ch.Mind)
                used=Counter()
                for e in seq:
                    h.event(e)
                    ch.advance(minds,e,m['affect']['means'])
                    def score(a):
                        x=ch.vector(h,a,minds[reader].level,False)
                        return sum(w*v for w,v in zip(m['physical'],x))-.8*used[a.verb]
                    a=max(h.available(reader),key=score)
                    used[a.verb]+=1
                    h.use(a,reader)
                records={}
                for e in ch.successors(events,h):
                    h.inherit(e)
                    records[family(e['actor'])]=inheritance(e,writer,letter['year'])
                items=ch.snapshot(h)
                if not all(k in items for k in ('letter','cloak')): continue
                a,b=records[family(reader)],records[family(writer)]
                for obj in ('letter','cloak'): items[obj]['mark']=h.objects[obj].mark()
                clues=inspect(items['letter'],items['cloak'],a['report'])
                kinds={e['kind'] for e in seq}
                y=dict(doubt=not letter['belief'],punishment='blood' in kinds,
                       mercy='mercy' in kinds,affection='love' in kinds)
                yield clues,y,a,b

def key(d):
    return json.dumps(d,sort_keys=True)

def fit(data):
    model=defaultdict(Counter)
    for x,y,_,_ in data:
        for size in range(len(x)+1):
            for fields in combinations(x,size):
                c=model[key({k:x[k] for k in fields})]
                c['n']+=1
                c.update(y)
    return dict(model)

def belief(table,x):
    # Back off to the most specific supported marginal for unseen combinations.
    for size in range(len(x),-1,-1):
        rows=[table.get(key({k:x[k] for k in fields})) for fields in combinations(sorted(x),size)]
        rows=[r for r in rows if r]
        if rows:
            return {t:(1+sum(r.get(t,0) for r in rows))/(2+sum(r['n'] for r in rows)) for t in TOPICS}

def evaluate(data,m):
    scores=defaultdict(Counter)
    for x,y,a,b in data:
        views={'pooled':x,'prior':{},**{who:{k:x[k] for k in keys} for who,keys in OWN.items()}}
        probs={name:belief(m['clues'],d) for name,d in views.items()}
        for role,record in [('reader_heir',a),('writer_heir',b)]:
            probs[role]=infer(m['history'],role,record)
        for view,p in probs.items():
            for t in TOPICS: scores[view][t]+=(p[t]-y[t])**2
    return {v:{t:round(s/len(data),6) for t,s in c.items()} for v,c in scores.items()}

if __name__=='__main__':
    path,base,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    m=json.load(gzip.open(base/'witness.gz'))
    rows=list(map(json.loads,path.open()))
    tr=[r for r in rows if r['case']<400]
    te=[r for r in rows if r['case']>=400]
    assert {r['native'] for r in tr}.isdisjoint(r['native'] for r in te)
    train=list(samples(tr,m))
    test=list(samples(te,m))
    m['clues']=fit(train)
    scores=dict(train=len(train),test=len(test),brier=evaluate(test,m))
    print(scores,flush=True)
    (out/'metrics.json').write_text(json.dumps(scores,indent=2)+'\n')
    with gzip.open(out/'dialogue.gz','wt') as f: json.dump(m,f)
