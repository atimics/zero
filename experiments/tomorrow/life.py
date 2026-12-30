"""Two meetings. Only observed signals enter the policy."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'speech'))
from show import *

N=len(REL)*2*len(MODES)
QUIET,EXIT,CUT,PLEDGE,REVEAL=range(N,N+5)
SPECIAL=['silence','leave','interrupt','promise','disclose']
ITEM=['cloak','letter']

class Book:
    def __init__(self,n,d):
        self.memory=np.zeros((2,n,d))
        self.sign=np.zeros((2,n,len(REL)))
        self.oath=np.zeros_like(self.sign)
        self.count=np.zeros_like(self.sign)
        self.style=np.zeros((2,n,len(MODES)))
        self.trust=np.ones((2,n))
        self.pledge=np.zeros((2,n))
        self.fact=np.zeros((2,n))
        self.doubt=np.zeros((2,n))
        self.last=np.full(n,-1)
        self.ask=np.zeros(n,bool)
        self.price=np.zeros(n)
        self.cut=np.zeros(n,bool)
        self.live=np.ones(n,bool)

    def features(self,i,r,day):
        cols=[self.memory[i,r],np.full(len(r),day),self.price[r],self.ask[r]]
        for j in (i,1-i):
            cols.extend(a[j,r] for a in (self.trust,self.pledge,self.fact,self.doubt,self.oath,self.sign))
        return np.column_stack(cols)

    def testify(self,i,r,t,s,oath):
        prev=self.sign[i,r,t]
        sworn=self.oath[i,r,t]
        flip=(prev*s<0)
        broken=sworn*s<0
        self.trust[i,r]*=np.where(broken,.25,np.where(flip,.6,1))
        self.oath[i,r,t]=np.where(oath,s,np.where(broken,0,sworn))
        self.sign[i,r,t]=s
        return flip*.32+broken*.85

    def settle(self,give):
        broken=self.pledge*(1-give)
        self.trust*=1-.8*broken
        return broken

class Lives(Arena):
    def __init__(self,m,pairs):
        super().__init__(m,pairs)
        self.observed=np.array([[2*c[i][0]-1 for c in pairs] for i in range(2)])
        self.need=np.array([[c[i][2] for c in pairs] for i in range(2)])
        self.prior={k:np.array(v) for k,v in m['speech'].items()}
        d=Book(1,len(self.terms)).features(0,[0],0).shape[1]
        for i in (0,1):
            k=str(i)
            size=d+len(self.private[i])
            self.weights['say'+k]=np.zeros((size,N+5))
            self.weights['bid'+k]=np.zeros((size+self.n,len(ACTIONS)))
            self.weights['give'+k]=np.zeros((size,2))
        if 'tomorrow' in m:
            self.weights={k:np.array(v) for k,v in m['tomorrow'].items()}

        # Cache the card-dependent part once per role. Catalog order is
        # relation, polarity, mode (fastest). The dynamic part uses views.
        self.fixed=[]
        self.dynamic=[]
        self.reply_bias=np.where(np.arange(len(MODES))==0,-2.,2.1)
        for i,table in enumerate(self.private):
            estimate=table[:,self.t]
            plaus=np.where(self.neg,1-estimate,estimate)
            w=self.prior['say'+str(i)]
            self.fixed.append(.12*w[:len(table)]+np.where(self.mode==0,.65,3*(plaus-.5))
                              -.35*self.neg-np.where(self.mode==6,.55,0))
            self.dynamic.append(w[len(table):])

    def speech_logits(self,b,i,r,c):
        logits=self.fixed[i][c]+.12*(b.memory[i,r]@self.dynamic[i])
        view=logits.reshape(len(r),len(REL),2,len(MODES))
        repeat=1.65*b.count[i,r]+.66*b.count[:,r].sum(0)
        view-=repeat[:,:,None,None]
        view-=.9*b.style[i,r,None,None,:]
        ask=np.flatnonzero(b.ask[r])
        view[ask,b.last[r[ask]]]+=self.reply_bias
        return logits

    def play(self,ids,rng=None,channel='normal',trace=False,script=None,*,adapter=None,collect=True):
        n=len(ids)
        b=Book(n,len(self.terms))
        gain=np.zeros((n,2))
        samples,actions=[],[]
        events=[[] for _ in ids] if trace else None
        def policy(kind,i,r,offset,extra=None):
            name=kind+str(i)
            c=self.cards[i,ids[r]]
            x=np.column_stack((np.eye(len(self.private[i]))[c],b.features(i,r,day)))
            if extra is not None: x=np.column_stack((extra,x))
            logits=offset+x@self.weights[name]
            if adapter is not None:
                adapter.adjust(kind,i,r,b,day,logits)
            if rng is None and not (collect or trace or script):
                return logits.argmax(1)
            p=softmax(logits)
            a=choose(p,rng)
            if adapter is not None and rng is not None:
                adapter.record(kind,i,r,p,a)
            if script and (day,kind,step,i) in script:
                a[:]=script[day,kind,step,i]
                assert np.all(p[np.arange(len(r)),a]>0)
            if collect: samples.append((name,i,x,p,a,r,day))
            if trace:
                for j,z in enumerate(r):
                    events[z].append([day,kind,i,int(a[j]),float(p[j,a[j]])])
            return a

        for day in (0,1):
            if day:
                yesterday=gain.copy()
                if channel=='promises': b.pledge.fill(0)
                if channel=='words': b.memory.fill(0)
                if channel=='forget': b=Book(n,len(self.terms))
                if channel=='ledger':
                    mem=b.memory
                    b=Book(n,len(self.terms))
                    b.memory=mem
                b.live[:]=True
                b.cut[:]=False
                b.ask[:]=False
                b.last[:]=-1
            for step in range(6):
                i=(step+day)%2
                r=np.flatnonzero(b.live & ~b.cut)
                b.cut[:]=False
                if not len(r): continue
                c=self.cards[i,ids[r]]
                logits=self.speech_logits(b,i,r,c)
                # Special acts compete with a category of many paraphrases.
                special=np.tile([.25,-.4,-.2,.6,.4],(len(r),1))
                special[:,2]=np.where((step>0)&(step<4)&(b.last[r]>=0),-.2,-1e8)
                special[:,3]=np.where((day==0)&(b.pledge[i,r]==0),2.0-.95*self.need[i,ids[r]]+.18*step,-1e8)
                special[:,4]=np.where(b.fact[i,r]==0,.4,-1e8)
                a=policy('say',i,r,np.column_stack((logits,special)))
                actions.append(a)
                silent=r[a==QUIET]
                b.doubt[i,silent]+=np.where(b.ask[silent],.65,.12)
                gain[silent,i]-=.09*b.ask[silent]
                gone=r[a==EXIT]
                b.live[gone]=False
                gain[gone,i]-=.6
                b.cut[r[a==CUT]]=True
                gain[r[a==CUT],i]-=.08
                b.pledge[i,r[a==PLEDGE]]=1
                exposed=r[a==REVEAL]
                b.fact[i,exposed]=self.observed[i,ids[exposed]]
                gain[exposed,i]-=.15+.19*(b.fact[i,exposed]<0)
                gain[exposed,1-i]+=.12
                spoken=r[a<N]
                u=a[a<N]
                t=self.t[u]
                mode=self.mode[u]
                answering=b.ask[spoken]&(b.last[spoken]==t)&(mode!=0)
                b.last[r]=-1
                b.ask[r]=False
                b.last[spoken]=t
                b.ask[spoken]=mode==0
                b.doubt[i,spoken]*=np.where(answering,.4,1.)
                reps=b.count[:,spoken,t].sum(0)
                b.count[i,spoken,t]+=1
                b.style[i,spoken,mode]+=1
                s=np.where(self.neg[u],-1,1)
                stated=mode!=0
                penalty=b.testify(i,spoken[stated],t[stated],s[stated],mode[stated]==6)
                gain[spoken[stated],i]-=penalty
                correct=.5+s*(self.truth[ids[spoken],t]-.5)
                gain[spoken,i]+=np.where(stated,.22*(correct-.5),.024)+.13*answering-.085*reps-.11*(mode==6)*(1-correct)
                weight=b.trust[i,spoken]/(1+reps)
                b.memory[1-i,spoken]=.78*b.memory[1-i,spoken]+self.lex[u]*weight[:,None]

            if day==0:
                # A departure before terms leaves the claim unresolved.
                node=np.where(b.live,self.hists.index(()),-1)
                gain[~b.live]-=1.35
                for step in range(4):
                    r=np.flatnonzero(node>=0)
                    if not len(r): break
                    i=step%2
                    j=node[r]
                    c=self.cards[i,ids[r]]
                    hist=np.eye(self.n)[j]
                    x=np.column_stack((hist,np.eye(len(self.private[i]))[c],b.memory[i,r]))
                    prior=self.base[j,ids[r]]+x@self.prior['bid'+str(i)]
                    # A disclosed object can no longer support a false public claim.
                    prior[:,:6:2]-=(b.fact[i,r,None]<0)*1e8
                    a=policy('bid',i,r,prior,hist)
                    gain[r]+=self.end[j,a,ids[r]]
                    node[r]=self.after[j,a]
                    b.price[r]=np.where(a<6,2-a//2,b.price[r])
                assert (node<0).all()

        # Simultaneous exchange. A walkout withholds both objects.
        give=np.zeros((2,n))
        r=np.flatnonzero(b.live)
        if len(r):
            for i in (0,1):
                other=1-i
                expect=b.trust[other,r]*(.5+.45*b.pledge[other,r])-.35*b.doubt[other,r]
                odds=2.6*(expect-.4)+1.6*b.pledge[i,r]-.5*self.need[i,ids[r]]
                give[i,r]=policy('give',i,r,np.column_stack((np.zeros(len(r)),odds)))
        broken=b.settle(give)
        for i in (0,1):
            gain[:,i]+=give[1-i]*(1+1.05*give[i])-give[i]*(-.28+1.56*self.need[i,ids])
            gain[:,i]+=.62*b.pledge[i]*give[i]
            gain[:,i]-=1.1*broken[i]+.3*(1-b.trust[i])
        return gain,samples,actions,(events,b,give,broken,yesterday)
def train(arena,counts,steps=360,size=192):
    rng=np.random.default_rng(93)
    avg={k:np.zeros_like(v) for k,v in arena.weights.items()}
    baseline=np.zeros((2,2,16))
    seen=set()
    turns=0
    for step in range(steps):
        ids=rng.choice(len(counts),size,p=counts/counts.sum())
        gains,samples,speeches,state=arena.play(ids,rng)
        returns=[gains,gains-state[-1]]
        seen.update(np.concatenate(speeches).tolist())
        turns+=sum(map(len,speeches))
        grad={k:np.zeros_like(v) for k,v in arena.weights.items()}
        for name,i,x,p,a,rows,day in samples:
            advantage=returns[day][rows,i]-baseline[day,i,arena.cards[i,ids[rows]]]
            entropy=-np.log(p.clip(1e-12))
            advantage+=.15*(entropy[np.arange(len(a)),a]-(p*entropy).sum(1))
            p[np.arange(len(a)),a]-=1
            grad[name]-=x.T@(p*advantage[:,None])/size
        for i in range(2):
            c=arena.cards[i,ids]
            for day in range(2):
                baseline[day,i]+=.08*np.bincount(c,returns[day][:,i]-baseline[day,i,c],minlength=16)/np.maximum(1,np.bincount(c,minlength=16))
        for k,w in arena.weights.items():
            avg[k]=.95*avg[k]+.05*grad[k]**2
            w+=.009*(grad[k]/(np.sqrt(avg[k])+.002)-.025*w)
    return dict(episodes=steps*size,decisions=turns,explored=len(seen))

if __name__=='__main__':
    base,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    m=json.load(gzip.open(base/'speech.gz'))
    arena=Lives(m,[tuple(map(tuple,p)) for p in m['plans']['pairs']])
    metrics=train(arena,np.array(m['plans']['counts']))
    print(metrics,flush=True)
    m['tomorrow']={k:v.tolist() for k,v in arena.weights.items()}
    m['training93']=metrics
    with gzip.open(out/'tomorrow.gz','wt') as f: json.dump(m,f)
