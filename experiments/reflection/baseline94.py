"""Same eight forecast checkpoints against the frozen #93 policy."""
from audit94 import *
base,path=map(Path,sys.argv[1:])
data=rows(path/'test.npz')
a,ids=arena(json.load(gzip.open(base/'tomorrow.gz')),data)
generations=[restore_minds(path/f'gen{i}.npz') for i in range(1,9)]
rng=np.random.default_rng(9400)
scores=[[],[]]
for batch in np.split(np.arange(len(data)),64):
    adapter=Reflection(generations[-1],data[batch],'frozen')
    g,_,_,state=a.play(ids[batch],rng,adapter=adapter,collect=False)
    for i,r,p,cache in adapter.forecasts:
        target=state[2][1-i,r]
        pred=np.column_stack((cache[2][:,:3],*[replay(pair[i],cache) for pair in generations]))
        scores[i].append((pred-target[:,None])**2)
print(json.dumps({w:np.vstack(x).mean(0).tolist() for w,x in zip(CAST,scores)},indent=2))
