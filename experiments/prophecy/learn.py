"""Sparse recurrent transition expert. No text, seed, names or future fields in features."""
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import csv, json, math, sys

SOCIAL = ('quiet','watch','blame')
HUNGER = ('steady','rise','fall')
SPLIT = 31600


def series(directory):
    for path in sorted(Path(directory).glob('*.tsv'),key=lambda p:int(p.stem)):
        with path.open() as stream:
            for (seed,arm),group in groupby(csv.reader(stream,delimiter='\t'),lambda r:tuple(map(int,r[:2]))):
                rows = list(group)
                assert [int(r[2]) for r in rows]==list(range(1,366,7))
                yield seed,arm,rows


def towns(row):
    for cell in row[13:]:
        name,*values = cell.split(',')
        yield name,tuple(map(int,values))


def sign(v):
    return 1 if v>0 else 2 if v<0 else 0


def transitions(rows):
    age,last,trail = -1,0,0
    previous = {}
    for a,b in zip(rows,rows[1:]):
        day,wars,lost,n,obs = map(int,a[2:7])
        if obs:
            age,last,trail = 0,sign(obs),(trail*3+sign(obs))%81
        elif age>=0:
            age+=1
        # Build a hierarchy of contexts, broadest first. No clock keyed by world ID.
        social = (wars,age,last,trail,n//5,lost//5)
        yield 'society',social,sign(int(b[6])),a,b,None
        for (name,x),(other,y) in zip(towns(a),towns(b),strict=True):
            assert name==other
            h,stock,incoming,prod,use,guard,prosperity=x
            delta = h-previous.get(name,h)
            previous[name]=h
            hunger=(int(h>0),min(stock,16),min(prod,16),use,min(incoming,12),
                    min(h,20),sign(delta),wars,guard//10,prosperity//10)
            yield 'hunger',hunger,sign(y[0]-h),a,b,(name,h,y[0],stock)


def keys(x):
    key=''
    yield key
    for value in x:
        key+='.'+str(value)
        yield key


def fit(directory):
    model={k:defaultdict(lambda:[0,0,0]) for k in ('society','hunger')}
    for seed,arm,rows in series(directory):
        if seed>=SPLIT: continue
        for task,x,y,*_ in transitions(rows):
            for key in keys(x):
                model[task][key][y]+=1
    return model


def predict(table,x):
    p=[1/3]*3
    for k in keys(x):
        counts=table.get(k)
        if not counts: break
        total=sum(counts)+16
        p=[(count+16*v)/total for count,v in zip(counts,p)]
    return p


def measure(model,directory):
    metrics=defaultdict(Counter)
    picks={}
    records=[]
    def score(key,p,y,baseline):
        m=metrics[key]
        guess=p.index(max(p))
        m['n']+=1
        m['correct']+=guess==y
        m['baseline']+=baseline==y
        m['bits']-=math.log2(p[y])
        m['actual_change']+=y!=0
        m['predicted_change']+=guess!=0
        m['hit_change']+=guess!=0 and y!=0
        return guess
    for seed,arm,rows in series(directory):
        if seed<SPLIT: continue
        for task,x,y,a,b,town in transitions(rows):
            p=predict(model[task],x)
            key=task+('_war' if arm else '_peace')
            guess=score(key,p,y,0)
            if town:
                if arm and guess and y and guess==y:
                    picks.setdefault(HUNGER[y],dict(seed=seed,day=int(a[2]),next_day=int(b[2]),
                        town=town[0],before=town[1],after=town[2],stock=town[3],
                        forecast=HUNGER[guess],probability=p[guess]))
                continue
            if not arm: continue
            timing=score('encounter_timing',[p[0],p[1]+p[2]],int(y!=0),0)
            metrics['encounter_timing']['eight_week_clock_correct']+=((x[1]==7)==bool(y))
            if y:
                conditional=[q/(1-p[0]) for q in p[1:]]
                base=int(model[task][''][2]>model[task][''][1])
                direction=score('given_encounter',conditional,y-1,base)
                if timing and guess:
                    event=dict(seed=seed,day=int(a[2]),next_day=int(b[2]),forecast=SOCIAL[guess],
                               probabilities=dict(zip(SOCIAL,p)),actual=SOCIAL[y],actor=b[7],other=b[8],
                               town=b[9],trust=int(b[10]),affinity=int(b[11]),source=b[12])
                    picks.setdefault('right_'+SOCIAL[y] if y==guess else 'wrong',event)
                    records.append(event)
    for m in metrics.values():
        for name in ['correct','baseline','bits']:
            m[name+'_per_row']=m[name]/m['n']
    return dict(train_rows={k:sum(t['']) for k,t in model.items()},metrics=metrics,examples=picks),records


if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    pairs=Counter((seed,arm) for seed,arm,_ in series(root))
    if pairs!=Counter((seed,arm) for seed in range(30000,32048) for arm in (0,1)):
        raise ValueError('incomplete or duplicated seed pairs')
    model=fit(root)
    (out/'expert.json').write_text(json.dumps(model,separators=(',',':')))
    result,events=measure(model,root)
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'encounters.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in events))
    print(result['train_rows'])
