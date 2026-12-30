from dialect import *

def audit(m,path):
    raw=np.load(path/'test.npz')['rows']
    train=np.load(path/'train.npz')['rows']
    for k in (0,1): assert not np.intersect1d(raw[:,k],train[:,k]).size
    x=raw[:,3:].astype(int)
    gens=[load96(path,g)[1] for g in range(1,9)]
    for ds in gens:
        for d in ds: assert not holdout(d['seen']).any()
    ds=gens[-1]
    t,delta=communicate(ds,x)
    metrics={}
    for day in range(2):
        losses=[]
        new=[]
        shifts=[]
        unique=set()
        for j in (2*day,2*day+1):
            for c in (0,1):
                k=2*j+c
                d=ds[k]
                r=community(x,j%2)==c
                y=target(x[r],j%2,day)
                words=t[j,r]
                local=decode(d,words)
                remote=decode(ds[k^1],words)
                earlier=decode(gens[0][k],words)
                losses.append(np.array([((z-y)**2).mean(1) for z in
                    (d['bias'],local,remote,earlier,delta[j,r]+np.where(
                     (community(x[r],1-j%2)==c)[:,None],d['bias'],ds[k^1]['bias']))]).T)
                codes=encode(evidence95(x[r],j%2),d['axes'])
                for code in np.unique(codes):
                    pool=np.array(list(itertools.product(*(d['words'][p,(code>>p)&1] for p in range(3)))))
                    mask=holdout(pool)&(pool[:,0]!=pool[:,2])
                    for p in range(3): mask &= np.isin(pool[:,p],d['seen'][:,p])
                    pool=pool[mask]
                    if not len(pool): continue
                    unique.update(map(tuple,pool))
                    # Each eligible life has equal weight, averaged across its reserved synonyms.
                    z=y[codes==code]
                    preds=(d['bias'][None,:],decode(d,pool),decode(d,pool,True),decode(d,pool[:,::-1]))
                    new.append(np.column_stack([((z[:,None,:]-p)**2).mean((1,2)) for p in preds]))
                for before,after in zip(gens,gens[1:]):
                    a,b=before[k],after[k]
                    common=sorted(set(map(tuple,a['seen']))&set(map(tuple,b['seen'])))
                    if common:
                        u=np.array(common)
                        shifts.extend(abs((decode(a,u)-a['bias'])-(decode(b,u)-b['bias'])).mean(1))
        metrics[['history','material'][day]]=dict(
            preferred_prior_local_other_first_actual=np.vstack(losses).mean(0).tolist(),
            reserved_prior_roles_bag_swapped=np.vstack(new).mean(0).tolist(),
            speaker_cases=sum(map(len,new)),unique_triples=len(unique),
            adjacent_shared=len(shifts),mean_centered_shift=float(np.mean(shifts)) if shifts else None)
    a,ids=arena(m,x[:,:13])
    minds=restore_minds(path/'mind8.npz')
    w=np.load(path/'listener8.npy')
    def replay(z):
        decisions=[]
        for r in np.split(np.arange(len(x)),64):
            player=Conversation(minds,x[r,:13],z[:,r],w)
            _,_,_,state=a.play(ids[r],adapter=player,collect=False)
            decisions.append(state[2].T)
        return np.vstack(decisions)
    full=replay(delta)
    metrics['games']=len(x)
    metrics['custody_changed_local']=int((full!=replay(communicate(ds,x,True)[1])).any(1).sum())
    metrics['custody_changed_muted']=int((full!=replay(np.zeros_like(delta))).any(1).sum())
    return metrics

if __name__=='__main__':
    base,path=map(Path,sys.argv[1:])
    print(json.dumps(audit(json.load(gzip.open(base/'tomorrow.gz')),path),indent=2))
