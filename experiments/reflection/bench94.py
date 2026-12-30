"""Paired timing against the previous scorer. Includes all game steps."""
from reflect import *
import time,statistics

def reference(self,b,i,r,c):
    private=np.eye(len(self.private[i]))[c]
    estimate=self.private[i][c][:,self.t]
    plaus=np.where(self.neg,1-estimate,estimate)
    q=self.mode==0
    same=b.last[r,None]==self.t
    echoes=b.count[:,r].sum(0)[:,self.t]
    prior=np.column_stack((private,b.memory[i,r]))@self.prior['say'+str(i)]
    logits=.12*prior+np.where(q,.65,3*(plaus-.5))-.35*self.neg
    logits+=same*b.ask[r,None]*np.where(q,-2.,2.1)
    logits-=1.65*b.count[i,r][:,self.t]+.66*echoes+.9*b.style[i,r][:,self.mode]
    logits-=np.where(self.mode==6,.55,0)
    return logits

def benchmark(m,data):
    a,ids=arena(m,data)
    scorers=[reference.__get__(a),a.speech_logits]
    times=[[],[]]
    for k in range(16):
        games=ids[k*384:(k+1)*384]
        results=[]
        for v in (k%2,1-k%2):
            a.speech_logits=scorers[v]
            t=time.perf_counter()
            g,s,_,_=a.play(games,np.random.default_rng(k))
            if k>=2: times[v].append(time.perf_counter()-t)
            results.append((g,s))
        assert np.array_equal(results[0][0],results[1][0])
        assert len(results[0][1])==len(results[1][1])
        for left,right in zip(results[0][1],results[1][1]):
            assert np.allclose(left[3],right[3],rtol=1e-12,atol=1e-13)
            assert np.array_equal(left[4],right[4])
    return dict(games=384,runs=14,median_ms=[1000*statistics.median(x) for x in times])

if __name__=='__main__':
    base,path=map(Path,sys.argv[1:])
    print(json.dumps(benchmark(json.load(gzip.open(base/'tomorrow.gz')),rows(path/'train.npz'))))
