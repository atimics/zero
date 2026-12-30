"""On-policy self-play over six speech decisions then up to four bargaining moves."""
from language import *
import numpy as np

TURN=6
ACTIONS=('claim2','ask2','claim1','ask1','claim0','ask0','accept','withdraw','trial','call')
def softmax(x):
    q=np.exp(x-x.max(1,keepdims=True))
    return q/q.sum(1,keepdims=True)

def choose(p,rng):
    if rng is None: return p.argmax(1)
    return (p.cumsum(1)<rng.random((len(p),1))).sum(1).clip(max=p.shape[1]-1)

def projection(m,cards):
    b,a=cards
    p=old.belief(m['clues'],{**evidence(0,b),**evidence(1,a)})
    # Artifact interpretations are uncertain. They are not historical labels.
    return [p['doubt'],p['punishment'],p['mercy'],p['affection'],a[3],
            1-a[0],.5+.35*b[0],.55+.3*a[0],.35+.35*p['mercy'],
            .5+.25*p['affection'],.5+.2*(1-b[0]),1-a[3]]

class Arena:
    def __init__(self,m,pairs):
        self.catalog=moves(m)
        self.pairs=pairs
        self.plan=Planner(m['plans'])
        self.terms=sorted(set(w for l in self.catalog for w in words(l['text'])))
        self.lex=np.array([self.encode(l['text']) for l in self.catalog])
        self.t=np.array([l['topic'] for l in self.catalog])
        self.neg=np.array([l['negative'] for l in self.catalog])
        self.mode=np.arange(len(self.t))%len(MODES)
        self.truth=np.array([projection(m,pair) for pair in pairs])
        self.cards=np.array([[self.plan.types[i].index(self.plan.closest(i,pair[i]))
                              for pair in pairs] for i in (0,1)])
        self.private=[]
        for i in range(2):
            state=[]
            for c in self.plan.types[i]:
                expected=sum(prob*np.array(projection(m,(o,c) if i else (c,o)))
                             for o,prob in self.plan.posterior(i,c,()).items())
                state.append(expected)
            self.private.append(np.array(state))
        self.weights={}
        self.hists=[tuple(k.split('/')) if k else () for k in m['plans']['policy']]
        self.n=len(self.hists)
        self.base=np.full((self.n,len(pairs),len(ACTIONS)),-1e8)
        self.after=np.zeros((self.n,len(ACTIONS)),int)
        self.end=np.zeros((self.n,len(ACTIONS),len(pairs),2))
        for j,h in enumerate(self.hists):
            for a in legal(h):
                k=ACTIONS.index(a)
                for r,pair in enumerate(pairs):
                    self.base[j,r,k]=.52*math.log(self.plan.policy(h,pair[len(h)%2])[a])
                nxt=h+(a,)
                if legal(nxt): self.after[j,k]=self.hists.index(nxt)
                else:
                    self.after[j,k]=-1
                    self.end[j,k]=[payoff(nxt,pair) for pair in pairs]
        for i in range(2):
            n=len(self.plan.types[i])
            self.weights['say'+str(i)]=np.zeros((n+len(self.terms),len(self.t)))
            self.weights['bid'+str(i)]=np.zeros((self.n+n+len(self.terms),len(ACTIONS)))

    def encode(self,line):
        x=Counter(words(line))
        v=np.array([x[t] for t in self.terms],float)
        return v/max(1,np.linalg.norm(v))

    def play(self,ids,rng=None,channel='normal',trace=False):
        n=len(ids)
        idx=np.arange(n)
        memory=np.zeros((2,n,len(self.terms)))
        visited=np.zeros((n,len(REL)),bool)
        speeches=[]
        bids=[]
        samples=[]
        truth=self.truth[ids]
        speech_reward=np.zeros((n,2))
        for step in range(TURN):
            i=step%2
            c=self.cards[i,ids]
            views=self.private[i]
            x=np.column_stack((np.eye(len(views))[c],memory[i]))
            name='say'+str(i)
            logits=x@self.weights[name]
            estimate=views[c][:,self.t]
            plaus=np.where(self.neg,1-estimate,estimate)
            question=self.mode==0
            # Keep risky testimony possible. Questions can concern either polarity.
            logits+=np.where(question,1.1-abs(plaus-.5),3*(plaus-.5))
            logits-=.55*self.neg
            logits-=np.where(visited[:,self.t],1e6,0)
            if step%2:
                # Answer the open issue. The content of a reply remains a choice.
                same=self.t[None,:]==self.t[speeches[-1]][:,None]
                logits+=same*3e6
                logits[:,question]-=2e6
                logits-=np.where(self.mode[None,:]==self.mode[speeches[-1]][:,None],1.,0.)
            else:
                logits[:,question]+=1.3
            if step>=2:
                logits-=np.where(self.mode[None,:]==self.mode[speeches[-2]][:,None],1.4,0.)
            p=softmax(logits)
            a=choose(p,rng)
            speeches.append(a)
            samples.append((name,i,x,p,a))
            topic=self.t[a]
            visited[idx,topic]=True
            correct=np.where(self.neg[a],1-truth[idx,topic],truth[idx,topic])
            # Accuracy and the public exposure of false oaths affect final utility.
            speech_reward[:,i]+=np.where(self.mode[a]==0,0.,(correct-.65)*np.where(self.mode[a]==6,.85,.35))
            msg=self.lex[a].copy()
            if rng is not None: msg*= (rng.random(n)>.12)[:,None]
            if channel=='muted': msg[:]=0
            if channel=='shuffle': msg=np.roll(msg,1,axis=0)
            memory[1-i]=.72*memory[1-i]+msg
        if channel=="bidmute": memory.fill(0)
        if channel=="bidshuffle": memory=np.roll(memory,1,axis=1)
        node=np.full(n,self.hists.index(()),int)
        reward=np.zeros((n,2))
        for step in range(4):
            active=np.flatnonzero(node>=0)
            if not len(active): break
            i=step%2
            r=ids[active]
            j=node[active]
            c=self.cards[i,r]
            name='bid'+str(i)
            x=np.column_stack((np.eye(self.n)[j],np.eye(len(self.private[i]))[c],memory[i,active]))
            p=softmax(self.base[j,r]+x@self.weights[name])
            a=choose(p,rng)
            samples.append((name,i,x,p,a,active))
            if trace:
                for k,pos in enumerate(active):
                    bids.append((int(pos),ACTIONS[a[k]],p[k].tolist()))
            reward[active]+=self.end[j,a,r]
            node[active]=self.after[j,a]
        assert (node<0).all()
        return reward+speech_reward,samples,speeches,bids

def train(arena,counts,steps=600,size=256):
    rng=np.random.default_rng(92)
    avg={k:np.zeros_like(v) for k,v in arena.weights.items()}
    baseline=np.zeros((2,16))
    seen=set()
    for step in range(steps):
        ids=rng.choice(len(counts),size,p=counts/counts.sum())
        gains,samples,speeches,_=arena.play(ids,rng)
        seen.update(np.concatenate(speeches).tolist())
        grad={k:np.zeros_like(v) for k,v in arena.weights.items()}
        for name,i,x,p,a,*rest in samples:
            rows=rest[0] if rest else np.arange(size)
            advantage=gains[rows,i]-baseline[i,arena.cards[i,ids[rows]]]
            p[np.arange(len(a)),a]-=1
            grad[name]-=x.T@(p*advantage[:,None])/size
        for i in range(2):
            c=arena.cards[i,ids]
            baseline[i]+=.08*np.bincount(c,gains[:,i]-baseline[i,c],minlength=16)/np.maximum(1,np.bincount(c,minlength=16))
        for k,w in arena.weights.items():
            avg[k]=.95*avg[k]+.05*grad[k]**2
            w+=.017*(grad[k]/(np.sqrt(avg[k])+.002)-.025*w)
    return dict(episodes=steps*size,spoken=steps*size*TURN,explored=len(seen))

if __name__=='__main__':
    base,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    m=json.load(gzip.open(base/'plans.gz'))
    arena=Arena(m,[tuple(map(tuple,p)) for p in m['plans']['pairs']])
    metrics=train(arena,np.array(m['plans']['counts']))
    print(metrics,flush=True)
    m['speech']={k:v.tolist() for k,v in arena.weights.items()}
    m['training']=metrics
    with gzip.open(out/'speech.gz','wt') as f: json.dump(m,f)
