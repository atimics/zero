from life import *

def counts(a,ids,channel='normal',rng=None):
    _,_,_,(events,b,give,broken,_)=a.play(ids,rng,channel,True)
    acts=[[[(kind,i,u) for d,kind,i,u,p in e if d==day] for e in events] for day in (0,1)]
    moves=Counter(SPECIAL[u-N] if u>=N else a.catalog[u]['mode'] for e in events for d,k,i,u,p in e if k=='say')
    return acts,give,dict(moves=dict(moves),surrender=int(give.sum()),broken=int(broken.sum()),damaged=int((b.trust<1).sum()))

def check(m,rows):
    a=Lives(m,[tuple(map(tuple,p)) for p,n in rows])
    ids=np.repeat(np.arange(len(rows)),[n for p,n in rows])
    report=dict(m['training93'],games=len(ids),pairs=len(rows),weights=sum(v.size for v in a.weights.values()))
    acts,give,report['greedy']=counts(a,ids)
    for channel in ('forget','ledger','promises','words'):
        alt,g,_=counts(a,ids,channel)
        assert acts[0]==alt[0]
        change=(g!=give).any(0)
        report[channel]=dict(day2=sum(x!=y for x,y in zip(acts[1],alt[1])),
            custody=int(change.sum()),types=len(set(ids[change].tolist())))
    demo=Lives(m,deals()[1])
    report['meeting_gifts']={k:demo.play(np.arange(2),channel=k)[3][2].T.astype(int).tolist() for k in ('normal','promises','words')}
    report['sampled']=counts(a,ids,rng=np.random.default_rng(93))[2]
    return report

def probes(m):
    # Match own cards while varying only the other's private card.
    a=Lives(m,[((1,2,1),(j,2,0,1)) for j in (0,1)])
    ids=np.arange(2)
    script={(0,'say',0,0):PLEDGE,(0,'say',1,1):QUIET,(0,'say',2,0):0,
            (0,'say',3,1):QUIET,(0,'say',4,0):0,(0,'say',5,1):QUIET,(1,'say',0,1):EXIT}
    _,samples,_,(e,b,g,broken,_)=a.play(ids,trace=True,script=script)
    for k,i,x,p,u,r,day in samples:
        if k=='say0' and not day: assert np.array_equal(x[0],x[1]) and np.allclose(p[0],p[1])
    assert (broken[0]==1).all() and (b.doubt[1]>.6).all()
    assert all(len([z for z in row if z[0]==0 and z[1]=='say'])==6 for row in e)
    assert all(len([z for z in row if z[0]==1])==1 for row in e)
    script[0,'say',3,1]=REVEAL
    _,samples,_,(_,b,_,_,_)=a.play(ids,trace=True,script=script)
    assert list(b.fact[1])==[-1,1]
    assert not np.array_equal(samples[4][2][0],samples[4][2][1])
    # Start with a question, answer by switching issues.
    script={(0,'say',0,0):0,(0,'say',1,1):19,(0,'say',2,0):CUT,(0,'say',4,0):EXIT}
    _,_,_,(e,b,_,_,_)=a.play(ids,trace=True,script=script)
    assert all(len([z for z in row if not z[0]])==4 for row in e)

if __name__=='__main__':
    base,out=map(Path,sys.argv[1:])
    m=json.load(gzip.open(out/'tomorrow.gz'))
    probes(m)
    print(json.dumps(check(m,json.loads((base/'test.json').read_text())),indent=2))
