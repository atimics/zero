"""Conditional outcome distributions from complete lives, predictions from prefixes."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys,gzip,statistics
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'symbols'))
from induce import engine
from decode import CASE,VOICE,visible

BRANCHES=('events','early_discovery')


def state(events):
    # Only observations already visible to the reader of the deed.
    s={}
    for e in events:
        k=e['kind']
        if k=='letter': s['belief']=e['belief']
        elif k=='secret': s['revealed']=e['truth']
        elif k in ('love','faith','marriage','exile','blood','mercy','fire','peace'): s[k]=1
    return s


def keys(s,start):
    yield '*'
    features={}
    for group in [('marriage','exile'),('belief','revealed','blood'),('mercy','fire','peace'),('love','faith')]:
        features.update({k:s[k] for k in group if k in s})
        if group[0]=='mercy': features['capital']=min(start,2)
        yield json.dumps(features,sort_keys=True)


def examples(row):
    for branch in BRANCHES:
        previous={}
        pairs=defaultdict(list)
        for e in row[branch]:
            if e['kind']=='legacy': previous[e['actor']]=e['estate']
            if e['kind'] in ('war','legacy'): continue
            pair=tuple(sorted([e['actor'],e['target']]))
            if all(p in previous for p in pair): pairs[pair].append(e)
        for seq in pairs.values():
            assert seq[-1]['kind']=='loss'
            start=previous[seq[-1]['actor']]
            delta=seq[-1]['estate']-start
            acted=int(any(e['kind']=='blood' for e in seq))
            prefix=[]
            for e in seq[:-1]:
                prefix.append(visible(e))
                yield (branch,pair),e['kind'],state(prefix),start,delta,acted


def train(rows):
    tables=defaultdict(Counter)
    for row in rows:
        seen=set()
        for who,k,s,b,d,a in examples(row):
            for key in dict.fromkeys(keys(s,b)):
                if (who,key) in seen: continue
                seen.add((who,key))
                tables[key][str(d)+' '+str(a)]+=1
    return dict(tables)


def forecast(tables,s,b):
    probs={}
    for k in dict.fromkeys(keys(s,b)):
        counts=tables.get(k,{})
        if not counts: continue
        n=sum(counts.values())
        alpha=8 if probs else 0
        probs={v:(counts.get(v,0)+alpha*probs.get(v,0))/(n+alpha)
               for v in sorted(set(probs)|set(counts))}
    return tuple(sum(p*int(v.split()[j]) for v,p in probs.items()) for j in (0,1))


def evaluate(rows,tables,tr):
    # Fixed, overlapping evaluation slices. No already observed retaliation in either.
    result={}
    for phase in ('letter','secret'):
        data=[(s,b,d,a) for r in rows for _,k,s,b,d,a in examples(r)
              if k==phase and 'blood' not in s]
        result[phase]={'n':len(data)}
        base=[(d,a) for r in tr for _,k,s,b,d,a in examples(r)
              if k==phase and 'blood' not in s]
        constant=(statistics.median(d for d,a in base),statistics.mean(a for d,a in base))
        for label in ['constant','fitted']:
            total=Counter()
            for s,b,d,a in data:
                y,p=forecast(tables,s,b) if label=='fitted' else constant
                total['estate_MAE']+=abs(y-d)
                total['blood_Brier']+=(a-p)**2
            result[phase][label]={k:round(v/len(data),5) for k,v in total.items()}
    return result


if __name__=='__main__':
    src,base,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    rows=list(map(json.loads,src.open()))
    tr=[r for r in rows if r['case']<400]
    te=[r for r in rows if r['case']>=400]
    assert {r['native'] for r in tr}.isdisjoint(r['native'] for r in te)
    tables=train(tr)
    metrics=evaluate(te,tables,tr)
    print(len(tables),metrics)
    (out/'evaluation.json').write_text(json.dumps(metrics,indent=2)+'\n')
    m=json.load(gzip.open(base/'symbols.gz'))
    m['outcomes']=tables
    with gzip.open(out/'model.gz','wt') as f: json.dump(m,f)
