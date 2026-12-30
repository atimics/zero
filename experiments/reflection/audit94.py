from reflect import *

def replay(m,cache):
    key,idx,original=cache
    stats=m.count[np.arange(4)[:,None],idx]
    ps=np.column_stack((original[:,0],((stats[:,:,1]+1)/(stats.sum(2)+2)).T))
    return (ps*softmax(-32*m.loss[key])).sum(1)

def audit(m,path):
    train=np.load(path/'train.npz')['rows']
    test=np.load(path/'test.npz')['rows']
    for col in (0,1): assert not np.intersect1d(train[:,col],test[:,col]).size
    tr=set(map(tuple,train[:,3:16]))
    data=test[:,3:16].astype(int)
    novel=np.array([tuple(x) not in tr for x in data])
    a,ids=arena(m,data)
    generations=[restore_minds(path/f'gen{i}.npz') for i in range(1,9)]
    result=dict(train=len(train),test=len(data),contexts=len(tr),test_contexts=len(set(map(tuple,data))),
                novel=int(novel.sum()),new_types=len(set(map(tuple,data[novel]))),policies={})
    for mode in ['frozen','prior','belief','speech','adaptive']:
        rng=np.random.default_rng(9400)
        gains=[]
        errors=[[],[]]
        gifts=[]
        broken=[]
        for batch in np.split(np.arange(len(data)),64):
            adapter=Reflection(generations[-1],data[batch],mode)
            g,_,_,state=a.play(ids[batch],rng,adapter=adapter,collect=False)
            gains.append(g)
            gifts.append(state[2].T)
            broken.append(state[3].T)
            if mode!='adaptive': continue
            for i,r,p,cache in adapter.forecasts:
                # Same public prefix and final-generation target for every checkpoint.
                target=state[2][1-i,r]
                pred=np.column_stack((cache[2][:,:3],*[replay(pair[i],cache) for pair in generations]))
                assert np.allclose(pred[:,-1],p)
                errors[i].append(np.column_stack((novel[batch[r]],(pred-target[:,None])**2)))
        result['policies'][mode]=dict(payoff=np.vstack(gains).mean(0).tolist(),
              give=np.vstack(gifts).sum(0).astype(int).tolist(),broken=int(np.vstack(broken).sum()))
        if mode=='adaptive':
            result['brier_columns']=['prior','pledge_context','local']+list(range(1,9))
            for name,parts in zip(CAST,errors):
                e=np.vstack(parts)
                mask=e[:,0]>0
                result[name]=dict(n=len(e),novel=int(mask.sum()),all=e[:,1:].mean(0).tolist(),
                                  unseen=e[mask,1:].mean(0).tolist())
    return result

if __name__=='__main__':
    base,path=map(Path,sys.argv[1:])
    print(json.dumps(audit(json.load(gzip.open(base/'tomorrow.gz')),path),indent=2))
