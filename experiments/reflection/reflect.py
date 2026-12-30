"""Independent character memories with recursive reliability estimates."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tomorrow'))
from stage93 import *

def rows(path):
    return np.load(path)['rows'][:,3:16].astype(int)

def arena(m,data):
    cards,ids=np.unique(data[:,:7],axis=0,return_inverse=True)
    return Lives(m,[(tuple(c[:3]),tuple(c[3:])) for c in cards]),ids.ravel()

# A mode policy pools decisions across topics. A pledge is its own mode.
GROUP=np.r_[np.arange(N)%len(MODES),np.arange(len(SPECIAL))+len(MODES)]
PROJ=np.eye(len(MODES)+len(SPECIAL))[GROUP]

class Mind:
    def __init__(self):
        # Local Beta posteriors. The four banks have separate address spaces.
        self.count=np.zeros((4,4096,2))
        self.loss=np.full((8,5),.25)
        self.actor=np.zeros((32,PROJ.shape[1]))
        self.value=np.zeros(32)
        self.seen=np.zeros(32)
        self.updates=0

    def forecast(self,own,partner,trust,doubt,price,claims):
        evidence,need,estate,dispute,faith=own.T
        key=partner.astype(int)+2*(trust<.9)+4*(doubt>0)
        local=key+8*price.astype(int)+24*need+48*evidence
        family=local+96*(estate//3+4*(dispute>0)+8*faith)
        signed=(claims[:,[3,4,5,11]]@np.array([1,3,9,27])+40).astype(int)
        indexes=np.stack([key,local,family,key+8*signed])
        stats=self.count[np.arange(4)[:,None],indexes]
        prior=np.clip(trust*(.5+.45*partner)-.35*doubt,.02,.98)
        pred=np.column_stack((prior,((stats[:,:,1]+1)/(stats.sum(2)+2)).T))
        weights=softmax(-32*self.loss[key])
        return (weights*pred).sum(1),(key,indexes,pred)

    def learn(self,trace,y):
        key,indexes,pred=trace
        # Predictions and gate weights are fixed before either outcome is visible.
        for j,idx in enumerate(indexes):
            np.add.at(self.count[j],(idx,y.astype(int)),1)
        costs=np.zeros_like(self.loss)
        np.add.at(costs,key,(pred-y[:,None])**2)
        n=np.bincount(key,minlength=len(costs))[:,None]
        self.loss+=(costs-self.loss*n)/(n+128)
        self.updates+=len(y)

    def reinforce(self,k,probs,acts,rewards):
        # Learn from the realised payoff, using only the previous baseline.
        advantage=(rewards-self.value[k]).clip(-4,4)
        grad=-probs
        grad[np.arange(len(k)),acts]+=1
        delta=np.zeros_like(self.actor)
        np.add.at(delta,k,advantage[:,None]*grad)
        n=np.bincount(k,minlength=len(self.value))
        self.actor+=.3*delta/(16+n[:,None])
        np.clip(self.actor,-1.5,1.5,out=self.actor)
        self.value+=(np.bincount(k,rewards,minlength=len(n))-self.value*n)/(64+n)
        self.seen+=n

class Reflection:
    def __init__(self,minds,data,mode='adaptive'):
        self.minds=minds
        self.mode=mode
        self.private=[data[:,[0,2,7,8,9]],data[:,[3,5,10,11,12]]]
        self.pending={}
        self.log=[]
        self.forecasts=[]

    def adjust(self,kind,i,r,b,day,logits):
        if kind=='bid': return
        own=self.private[i][r]
        mind=self.minds[i]
        if kind=='say':
            k=day*16+own[:,1]*8+(own[:,3]>0)*4+b.ask[r]*2+b.pledge[1-i,r].astype(int)
            self.pending[i]=(k,day)
            if self.mode in ('adaptive','speech'):
                logits+=mind.actor[k][:,GROUP]
            return
        j=1-i
        belief,cache=mind.forecast(own,b.pledge[j,r],b.trust[j,r],b.doubt[j,r],b.price[r],b.sign[j,r])
        self.forecasts.append((i,r,belief,cache))
        if self.mode in ('adaptive','belief','prior'):
            if self.mode=='prior': belief=cache[2][:,0]
            # Expected marginal payoff of giving, net of retention and forfeiture.
            margin=1.05*belief+.28-1.56*own[:,1]+b.pledge[i,r]*(1.72+.24*b.trust[i,r])
            logits[:,1]+=2*margin

    def record(self,kind,i,r,p,a):
        if kind=='say':
            k,day=self.pending[i]
            self.log.append((i,day,r,k,p@PROJ,GROUP[a]))

    def finish(self,gain,state,learn=False):
        _,_,give,_,yesterday=state
        losses=[]
        for i,r,p,cache in self.forecasts:
            y=give[1-i,r]
            losses.append((i,r,(np.column_stack((cache[2][:,:3],p))-y[:,None])**2))
            if learn: self.minds[i].learn(cache,y)
        if learn:
            for i in (0,1):
                records=[(k,prob,a,(gain-yesterday if day else gain)[r,i])
                         for role,day,r,k,prob,a in self.log if role==i]
                if records:
                    self.minds[i].reinforce(*(np.concatenate(x) for x in zip(*records)))
        return losses

def save(path,minds):
    np.savez_compressed(path,**{str(i)+k:v for i,m in enumerate(minds) for k,v in vars(m).items()})

def restore_minds(path):
    out=[Mind(),Mind()]
    with np.load(path) as f:
        for i,m in enumerate(out):
            for k in vars(m):
                v=f[str(i)+k]
                setattr(m,k,v if v.ndim else v.item())
    return out

def fit(m,path):
    data=rows(path/'train.npz')
    a,ids=arena(m,data)
    minds=[Mind(),Mind()]
    rng=np.random.default_rng(94)
    stats=[]
    # Case blocks are chronological by seed. Both arms stay in one generation.
    for gen,block in enumerate(np.split(np.arange(len(data)),8),1):
        rng.shuffle(block)
        costs=[[],[]]
        gains=[]
        for batch in np.split(block,64):
            adapter=Reflection(minds,data[batch])
            g,_,_,state=a.play(ids[batch],rng,adapter=adapter,collect=False)
            for i,r,err in adapter.finish(g,state,True): costs[i].append(err)
            gains.append(g)
        save(path/f'gen{gen}.npz',minds)
        report=dict(generation=gen,games=len(block),brier=[np.vstack(x).mean(0).tolist() for x in costs],
                    payoff=np.vstack(gains).mean(0).tolist(),updates=[x.updates for x in minds])
        stats.append(report)
        print(gen,report['brier'][0],report['payoff'],flush=True)
    (path/'progress.json').write_text(json.dumps(stats,indent=2)+'\n')

if __name__=='__main__':
    base,path=map(Path,sys.argv[1:])
    fit(json.load(gzip.open(base/'tomorrow.gz')),path)
