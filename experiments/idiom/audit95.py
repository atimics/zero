from speak95 import *

def evaluate(m,path):
    data=np.load(path/'test.npz')['rows'][:,3:].astype(int)
    x=data[:,:13]
    order=np.random.default_rng(9595).permutation(len(x))
    out=[]
    for gen in range(1,9):
        langs,archive=load95(path/f'idiom{gen}.json')
        signs,delta=messages(langs,x)
        info=archive['history'][-1]
        for day in range(2):
            errors=[]
            for j in (day*2,day*2+1):
                y=target(data,j%2,day)
                prior=(langs[j].base[:4]+1)/(langs[j].base[4]+2)
                pred=delta[j]+prior
                errors.append([np.mean((y-v)**2) for v in (prior,pred,pred[order])])
            info[['history','material'][day]]=np.mean(errors,axis=0).tolist()
        out.append(info)
    a,ids=arena(m,x)
    minds=restore_minds(path/'mind95-8.npz')
    weights=np.load(path/'listen8.npy')
    def run(d):
        turns=[]
        gifts=[]
        for idx in np.split(np.arange(len(ids)),64):
            player=Conversation(minds,x[idx],d[:,idx],weights)
            _,_,_,(events,b,give,_,_)=a.play(ids[idx],adapter=player,collect=False,trace=True)
            turns.extend([[(kind,i,u) for _,kind,i,u,_ in e] for e in events])
            gifts.append(give.T)
        return turns,np.vstack(gifts)
    full,gifts=run(delta)
    changes={}
    for name,alt in [('muted',np.zeros_like(delta)),('shuffled',delta[:,order])]:
        other,g=run(alt)
        changes[name]=dict(actions=sum(u!=v for u,v in zip(full,other)),
                           custody=int((g!=gifts).any(1).sum()))
    return dict(games=len(ids),columns=['unconditional','received','permuted'],generations=out,changes=changes)

if __name__=='__main__':
    base,path=map(Path,sys.argv[1:])
    print(json.dumps(evaluate(json.load(gzip.open(base/'tomorrow.gz')),path),indent=2))
