from show import *

def run(a,ids,channel):
    _,_,speech,bids=a.play(ids,channel=channel,trace=True)
    histories=[() for _ in ids]
    for k,act,_ in bids: histories[k]+=(act,)
    return np.array(speech),histories,[outcome(h,a.pairs[j]) for h,j in zip(histories,ids)]

def audit(m,rows):
    a=restore(m,[tuple(map(tuple,p)) for p,n in rows])
    ids=np.repeat(np.arange(len(rows)),[n for p,n in rows])
    np.random.default_rng(92).shuffle(ids)
    speech,histories,settled=run(a,ids,'normal')
    report=dict(**m['training'],parameters=sum(w.size for w in a.weights.values()),
                strings=len(set(l['text'] for l in a.catalog)),test=len(ids),types=len(rows))
    for channel in ('muted','bidmute','bidshuffle'):
        s,h,o=run(a,ids,channel)
        report[channel]=dict(dialogue=int((speech!=s).any(0).sum()),
            actions=sum(x!=y for x,y in zip(histories,h)),
            outcome=sum(x!=y for x,y in zip(settled,o)),
            transfer=sum(x[0]!=y[0] for x,y in zip(settled,o)))
    demo=restore(m,deals()[1])
    report['meetings']={c:run(demo,np.arange(2),c)[1] for c in ('normal','muted','bidmute')}
    return report

if __name__=='__main__':
    base,out=map(Path,sys.argv[1:])
    print(json.dumps(audit(json.load(gzip.open(out/'speech.gz')),json.loads((base/'test.json').read_text())),indent=2))
