"""One inherited signal per speaker at the opening of each meeting."""
from learn95 import *

def messages(langs,x,shuffle=None):
    spoken=[]
    delta=[]
    for j,d in enumerate(langs):
        signals=d.select(x,j%2)
        if shuffle is not None: signals=[signals[k] for k in shuffle]
        spoken.append(signals)
        delta.append(d.decode(signals)-(d.base[:4]+1)/(d.base[4]+2))
    return spoken,np.array(delta)

class Conversation(Reflection):
    def __init__(self,minds,x,delta,weights):
        super().__init__(minds,x)
        self.delta=delta
        self.weights=weights
        self.pending_give=[]

    def adjust(self,kind,i,r,b,day,logits):
        super().adjust(kind,i,r,b,day,logits)
        # Only the other speaker's public surface string reaches the listener.
        heard=self.delta[1-i,r]
        if kind=='say':
            # First four relations are the same four events as the history labels.
            view=logits[:,:4*2*len(MODES)].reshape(len(r),4,2,len(MODES))
            view[:,:,0,1:]+=1.5*heard[:,:,None]
            view[:,:,1,1:]-=1.5*heard[:,:,None]
        if kind=='give':
            z=np.column_stack((heard,self.delta[3-i,r]))
            prior=self.forecasts[-1][2].clip(.001,.999)
            p=1/(1+np.exp(-np.log(prior/(1-prior))-z@self.weights[i]))
            logits[:,1]+=2.1*(p-prior)
            self.pending_give.append((i,r,z,p))

    def update(self,gain,state):
        self.finish(gain,state,True)
        for i,r,z,p in self.pending_give:
            self.weights[i]+=.7*z.T@(state[2][1-i,r]-p)/len(r)

def fit95(m,path):
    data=rows(path/'train.npz')
    a,ids=arena(m,data)
    minds=restore_minds(path/'gen8.npz')
    rng=np.random.default_rng(9501)
    w=np.zeros((2,8))
    for gen,block in enumerate(np.split(np.arange(len(data)),8),1):
        langs,_=load95(path/f'idiom{gen}.json')
        rng.shuffle(block)
        for batch in np.split(block,64):
            x=data[batch]
            _,delta=messages(langs,x)
            player=Conversation(minds,x,delta,w)
            gain,_,_,state=a.play(ids[batch],rng,adapter=player,collect=False)
            player.update(gain,state)
        save(path/f'mind95-{gen}.npz',minds)
        np.save(path/f'listen{gen}.npy',w)
        print(gen,len(block),np.linalg.norm(w),flush=True)

if __name__=='__main__':
    base,path=map(Path,sys.argv[1:])
    fit95(json.load(gzip.open(base/'tomorrow.gz')),path)
