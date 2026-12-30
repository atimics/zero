"""A personal language model updated during the book replay."""
from shelf import ROOT, replay, asdict, tokens, WORKS, pages, hashlib
import sys
sys.path.insert(0,str(ROOT/'dialects'))
from dialect import *

HEIRS=('Corin Gannet','Mera Rillbank')

def resonance(reader,seq):
    # Log-count lexical priming plus adjacent-word familiarity.
    singles=sum(math.log1p(reader.words[w]) for w in seq)
    adjacent=sum(math.log1p(reader.pairs[p]) for p in zip(seq,seq[1:]))
    return (singles+2*adjacent)/max(1,len(seq))

def voices(ds,vocab,x,readers):
    signals,delta=communicate(ds,x)
    for j in range(4):
        i=j%2
        for r,persons in enumerate(readers):
            reader=persons[i]
            d=ds[2*j+community(x,i)[r]]
            listener=ds[2*j+community(x,1-i)[r]]
            code=encode(evidence95(x[r:r+1],i),d['axes'])[0]
            usual=signals[j,r]
            pool=d['seen']
            # Change synonyms only within the speaker's original semantic code.
            keep=np.ones(len(pool),bool)
            for p in range(3):
                keep &= np.isin(pool[:,p],d['words'][p,(code>>p)&1])
            choices=np.vstack((usual,pool[keep]))
            intended=decode(d,choices[:1])
            cost=((decode(d,choices)-intended)**2).sum(1)
            score=np.array([resonance(reader,[vocab[w] for w in t]) for t in choices])
            signals[j,r]=choices[(score-4*cost).argmax()]
            delta[j,r]=decode(listener,signals[j,r:r+1])[0]-listener['bias']
    return signals,delta

class Reading(Conversation):
    def condition(self,readers,catalog):
        self.bias=np.array([[[resonance(person[i],words(l['text'])) for l in catalog]
                             for person in readers] for i in range(2)])
        self.bias-=self.bias.mean(axis=2,keepdims=True)
    def adjust(self,kind,i,r,b,day,logits):
        super().adjust(kind,i,r,b,day,logits)
        if kind=='say': logits[:,:N]+=.6*self.bias[i,r]

def library(access,lose_copies=False):
    row=json.loads((ROOT/'composition/case.jsonl').read_text())
    return [replay(row[key],row['case'],76,access,lose_copies) for key in old.BRANCHES]

def ledger(s):
    return dict(year=s.t,books=[asdict(b) for b in s.books.values()],events=s.log,
                readers={who:dict(entered=p.entered,read=p.read,words=sum(p.words.values()))
                         for who,p in s.people.items()})

def performance(m,minds,path,access=True,lose_copies=False):
    worlds=library(access,lose_copies)
    readers=[[s.people[w] for w in HEIRS] for s in worlds]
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
    signals,delta=voices(ds,vocab,np.array(data),readers)
    adapter=Reading(minds,np.array(data),delta,np.load(path/"listener8.npy"))
    a=Lives(m,pairs)
    adapter.condition(readers,a.catalog)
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
        d["library"]=ledger(worlds[j])
        print(key)
        for t in d['turns']:
            print(t['day'],t['speaker'],' '.join(l['text'] for l in t['lines']) or '['+t['action']+']')
    return result

if __name__=='__main__':
    base,path=map(Path,sys.argv[1:])
    result=performance(json.load(gzip.open(base/'tomorrow.gz')),restore_minds(path/'mind8.npz'),path)
    (path/'meetings97.json').write_text(json.dumps(result,indent=1)+'\n')
