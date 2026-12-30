"""Frozen greedy performances, including every utterance and every public action."""
from dialect import *

def performance(m,minds,path):
    people,pairs=deals()
    groups=json.loads((ROOT/'witness/performance.json').read_text())
    data=[]
    for branch,pair in zip(old.BRANCHES,pairs):
        traits=[]
        for w in ('Corin Gannet','Mera Rillbank'):
            h=groups[branch][w]['packet']['facts']
            traits.extend((h['estate'],h['dispute'],int(h['faith']=='Hearth')))
        data.append([*pair[0],*pair[1],*traits])
    vocab,ds=load96(path,8)
    forge=Forge(m)
    signals,delta=communicate(ds,np.array(data))
    adapter=Conversation(minds,np.array(data),delta,np.load(path/"listener8.npy"))
    a=Lives(m,pairs)
    _,_,_,(events,b,give,broken,_)=a.play(np.arange(2),adapter=adapter,trace=True,collect=False)
    result={}
    for j,key in enumerate(old.BRANCHES):
        result[key]=d=render(m,a,pairs[j],people[j],events[j])
        d['beliefs']={CAST[i]:float(p[k]) for i,r,p,_ in adapter.forecasts for k,z in enumerate(r) if z==j}
        moves=d["turns"]
        d["turns"]=[]
        for day in (0,1):
            for i in (day,1-day):
                triple=signals[2*day+i,j]
                sub,verb,patient=[vocab[k] for k in triple]
                forge.rng.seed(96+int(triple@np.array([1,len(vocab),len(vocab)**2])))
                form=forge.realize({'nsubj':(sub,''),'obj':(patient,'')},verb)
                form.update(roles=[sub,verb,patient],heard_delta=delta[2*day+i,j].tolist())
                d["turns"].append(dict(day=day+1,speaker=CAST[i],action="invention",lines=[form]))
            d["turns"].extend(t for t in moves if t["day"]==day+1)
        d.update(credibility=b.trust[:,j].tolist(),broken=broken[:,j].tolist())
        print(key)
        for t in d['turns']:
            print(t['day'],t['speaker'],' '.join(l['text'] for l in t['lines']) or '['+t['action']+']')
    return result

if __name__=='__main__':
    base,path=map(Path,sys.argv[1:])
    result=performance(json.load(gzip.open(base/'tomorrow.gz')),restore_minds(path/'mind8.npz'),path)
    (path/'meetings96.json').write_text(json.dumps(result,indent=1)+'\n')
