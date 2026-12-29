"""Retrain the poet on filtered lines only. Preserve run-one decoder and evidence."""
from chorus import *


def refit(source,out):
    edges=Counter()
    counts=Counter()
    splits=Counter()
    works={}
    seen=set()
    with source.open() as stream:
        for line in stream:
            r=json.loads(line)
            work,split=r['work'],r['split']
            assert works.setdefault(work,split)==split
            splits[split]+=1
            t=tuple(r['tokens'])
            assert t not in seen and r['terminal']==t[-1]
            seen.add(t)
            if split!='train': continue
            w=['^',*t,'$']
            for j in range(1,len(w)):
                for n in range(1,min(3,j+1)+1):
                    counts[' '.join(w[j+1-n:j+1])]+=1
            if not 6<=len(t)<=12 or r['text'][-1] not in '.?!;,:': continue
            edges['start',*t[:4]]+=1
            edges['end',*t[-4:]]+=1
            for i in range(1,len(t)-4):
                edges['mid',*t[i:i+4]]+=1
    with gzip.open(out/'clean-poet.json.gz','wt') as f: json.dump(counts,f)
    with gzip.open(out/'clean-edges.tsv.gz','wt') as f:
        for k,n in edges.items(): print(*k,n,file=f,sep='\t')
    return counts,edges,splits,len(works)


if __name__=='__main__':
    root,out,source=map(Path,sys.argv[1:])
    counts,edges,splits,works=refit(source,out)
    banned=set()
    for title in ('shakespeare','blake'):
        text=(Path(__file__).resolve().parents[2]/'corpus'/(title+'.txt')).read_text()
        banned.update(five(tokens(text)))
    pool=learn(edges,banned)
    experts=json.loads((out/'experts.json').read_text())
    new=[play(seed,load(root,seed),experts,(counts,banned),pool) for seed in range(SPLIT,51080)]
    old=json.loads((out/'plays.json').read_text())
    assert [p['evidence'] for p in old]==[p['evidence'] for p in new]
    def audit(plays):
        endings=Counter(tuple(p['sections'][-1]['lines']) for p in plays)
        lines=[l for p in plays for s in p['sections'] for l in s['lines']]
        return dict(distinct_lines=len(set(lines)),distinct_endings=len(endings),
                    most_common_ending=max(endings.values()))
    for p in new:
        assert banned.isdisjoint(five(tokens(' '.join(l for s in p['sections'] for l in s['lines']))))
    stats=dict(splits=splits,works=works,original=audit(old),refit=audit(new))
    print(stats)
    (out/'refit.json').write_text(json.dumps(stats,indent=2)+'\n')
    (out/'Refit.md').write_text(markdown(new))
