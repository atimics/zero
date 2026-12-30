"""Frozen greedy performances, including every utterance and every public action."""
from reflect import *

def performance(m,minds):
    people,pairs=deals()
    groups=json.loads((ROOT/'witness/performance.json').read_text())
    data=[]
    for branch,pair in zip(old.BRANCHES,pairs):
        traits=[]
        for w in ('Corin Gannet','Mera Rillbank'):
            h=groups[branch][w]['packet']['facts']
            traits.extend((h['estate'],h['dispute'],int(h['faith']=='Hearth')))
        data.append([*pair[0],*pair[1],*traits])
    adapter=Reflection(minds,np.array(data))
    a=Lives(m,pairs)
    _,_,_,(events,b,give,broken,_)=a.play(np.arange(2),adapter=adapter,trace=True,collect=False)
    result={}
    for j,key in enumerate(old.BRANCHES):
        result[key]=d=render(m,a,pairs[j],people[j],events[j])
        d['beliefs']={CAST[i]:float(p[k]) for i,r,p,_ in adapter.forecasts for k,z in enumerate(r) if z==j}
        d.update(credibility=b.trust[:,j].tolist(),broken=broken[:,j].tolist())
        print(key)
        for t in d['turns']:
            print(t['day'],t['speaker'],' '.join(l['text'] for l in t['lines']) or '['+t['action']+']')
    return result

if __name__=='__main__':
    base,path=map(Path,sys.argv[1:])
    result=performance(json.load(gzip.open(base/'tomorrow.gz')),restore_minds(path/'gen8.npz'))
    (path/'meetings94.json').write_text(json.dumps(result,indent=1)+'\n')
