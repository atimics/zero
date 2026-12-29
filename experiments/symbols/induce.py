"""Transfer simulation neighbourhoods to verse via shared event labels."""
from collections import defaultdict,Counter
from pathlib import Path
import sys,math,json,gzip,random
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'earned'))
import fit
from fit import engine,train


def participants(e):
    people=list(dict.fromkeys((e['actor'],e['target'])))
    for i,who in enumerate(people):
        yield who,e['creeds'][i].lower() if 'creeds' in e else e['kind']


def lives(path):
    records=[]
    seeds=set()
    seen=set()
    for r in map(json.loads,path.open()):
        if r['case']>=400: continue
        assert r['native']!=51064
        seeds.add(r['native'])
        seen.add(r['case'])
        for branch in ('events','early_discovery'):
            by=defaultdict(list)
            for e in r[branch]:
                for who,k in participants(e): by[who].append(k)
            records.extend(by.values())
    print(len(seen),len(seeds),len(records))
    return records


def context(records,shuffle=False):
    pool=[k for seq in records for k in seq]
    if shuffle:
        random.Random(81).shuffle(pool)
        it=iter(pool)
        records=[[next(it) for _ in seq] for seq in records]
    freq=Counter(pool)
    c=defaultdict(Counter)
    for seq in records:
        for i,k in enumerate(seq):
            for j in range(max(0,i-2),min(len(seq),i+3)):
                if seq[j]!=k: c[k][seq[j]]+=1/abs(i-j)
    result={}
    for k,row in c.items():
        v={w:max(0,math.log(n*len(pool)/freq[w]/sum(row.values()))) for w,n in row.items()}
        z=sum(v.values()) or 1
        result[k]={w:s/z for w,s in v.items() if s}
    return result


def bridge(lines,m,labels):
    uni=m['poet']['uni']
    tags=m['syntax']['tags']
    nouns={w for w,t in tags.items() if w.isalpha() and uni.get(w,0)>=8
           and t.get('NN',0)>.55*sum(t.values()) and w not in labels}
    counts=defaultdict(Counter)
    for r in map(json.loads,lines.open()):
        if r['split']!='train': continue
        tokens=set(r['tokens'])
        for k in tokens & labels: counts[k].update(tokens & nouns)
    result={}
    for k in labels:
        raw={w:math.log1p(n)*math.log(1+n*uni['^']/(uni[k]*uni[w])) for w,n in counts[k].items()}
        z=max(raw.values(),default=1)
        result[k]={w:s/z for w,s in raw.items()}
    return result


def project(ctx,links):
    result={}
    for k,neighbours in ctx.items():
        scores=Counter(links[k])
        for label,weight in neighbours.items():
            for w,s in links[label].items(): scores[w]+=1.35*weight*s
        result[k]=dict(sorted(scores.items(),key=lambda p:(-p[1],p[0]))[:8])
    return result


def actions(ud,m):
    # Observed surface forms with an object and subject. No verb whitelist.
    verbs=Counter()
    for _,nodes in train.syntax.examples(ud/'en_ewt-ud-train.conllu'):
        rel=defaultdict(set)
        for _,_,_,p,r in nodes.values(): rel[p].add(r)
        for i,(word,lemma,pos,_,_) in nodes.items():
            if pos=='VBD' and {'nsubj','obj'}<=rel[i] and word.isalpha():
                if m['poet']['uni'].get(word,0)>=3: verbs[word]+=1
    return verbs


if __name__=='__main__':
    ud,lines,path,out=map(Path,sys.argv[1:])
    m=json.load(gzip.open(out/'earned.gz'))
    data=lives(path)
    ctx=context(data)
    links=bridge(lines,m,set(ctx))
    symbols=project(ctx,links)
    control=project(context(data,True),links)
    changes=sum(set(s)-set(control[k])!=set() for k,s in symbols.items())
    print('changed inventories',changes,'of',len(symbols))
    m.update(symbols=symbols,verbs=actions(ud,m),contexts=ctx,links=links)
    print('verbs',len(m['verbs']))
    (out/'induction.json').write_text(json.dumps(dict(symbols=symbols,shuffled=control,context=ctx),indent=2)+'\n')
    with gzip.open(out/'symbols.gz','wt') as f: json.dump(m,f)
