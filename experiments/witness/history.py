"""Fit evidence-conditioned distributions. Targets are private simulator records."""
from pathlib import Path
from collections import defaultdict,Counter
import sys,json,gzip,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'heirloom'))
import chronicle as ch
from chronicle import CASE,BRANCHES,VOICE

def family(name):
    return name.split()[-1]

def inheritance(e,writer,filed):
    deed=e.get('deed') or {}
    match=deed.get('writer')==writer and deed.get('filed')==filed
    return dict(dispute=min(3,e['dispute']),report=deed['belief'] if match else None,
                estate=min(10,e['estate']),faith=e['faith'])

def testimony(seq):
    heard={e['kind'] for e in seq}
    letter=next(e for e in seq if e['kind']=='letter')
    return dict(punishment='blood' in heard,forgiveness='mercy' in heard,
                kept=letter['truth'],separation='exile' in heard)

def groups(rows):
    for row in rows:
        for b in BRANCHES:
            seqs=defaultdict(list)
            legacy={}
            for e in row[b]:
                k=e['kind']
                if k=='legacy': legacy[e['year'],family(e['actor'])]=e
                elif k!='war': seqs[tuple(sorted([e['actor'],e['target']]))].append(e)
            for seq in seqs.values():
                letter=next(e for e in seq if e['kind']=='letter')
                reader,writer=letter['target'],letter['actor']
                kinds={e['kind'] for e in seq}
                yield 'writer',testimony(seq),dict(doubt=not letter['belief'])
                for role,person in [('reader_heir',reader),('writer_heir',writer)]:
                    e=legacy.get((letter['year']+20,family(person)))
                    if e:
                        yield role,inheritance(e,writer,letter['year']),dict(
                            punishment='blood' in kinds,mercy='mercy' in kinds,
                            affection='love' in kinds,doubt=not letter['belief'])

def keys(role,evidence):
    yield role
    parts=[role]
    for k,v in evidence.items():
        parts.append(f'{k}={v}')
        yield '|'.join(parts)

def fit(rows):
    counts=defaultdict(Counter)
    for role,evidence,labels in groups(rows):
        for key in keys(role,evidence):
            counts[key]['n']+=1
            counts[key].update(labels)
    return dict(counts)

def infer(table,role,evidence):
    p={k:.5 for k in table[role] if k!='n'}
    for key in keys(role,evidence):
        if key in table:
            row=table[key]
            p={k:(row.get(k,0)+12*v)/(row['n']+12) for k,v in p.items()}
    return p

def evaluate(table,rows):
    result=defaultdict(Counter)
    for role,x,y in groups(rows):
        p=infer(table,role,x)
        base=infer(table,role,{})
        for k,v in y.items():
            r=result[role+' '+k]
            r['n']+=1
            r['prior']+=(base[k]-v)**2
            r['evidence']+=(p[k]-v)**2
    return {k:{z:round(v/r['n'],6) if z!='n' else v for z,v in r.items()} for k,r in result.items()}

if __name__=='__main__':
    path,base,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    rows=list(map(json.loads,path.open()))
    tr=[r for r in rows if r['case']<400]
    te=[r for r in rows if r['case']>=400]
    assert {r['native'] for r in tr}.isdisjoint(r['native'] for r in te)
    table=fit(tr)
    stats=evaluate(table,te)
    print({k:v['n'] for k,v in table.items() if '|' not in k},stats,flush=True)
    (out/'metrics.json').write_text(json.dumps(stats,indent=2)+'\n')
    m=json.load(gzip.open(base/'world.gz'))
    m['history']=table
    with gzip.open(out/'witness.gz','wt') as f: json.dump(m,f)
