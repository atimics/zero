"""Compose from induced symbols. No borrowed comparison phrases."""
from induce import participants,engine,Path,sys,json,gzip,math,Counter
from decode import CASE,VOICE,visible
from functools import lru_cache
from itertools import product


def prepare(out):
    m=json.load(gzip.open(out/'symbols.gz'))
    m.update(banned=engine.blocklist(),images={k:[] for k in engine.CUES},allowed={})

    @lru_cache(None)
    def role(noun,rel):
        scores={}
        for v,n in m['verbs'].items():
            evidence=m['relations'].get(' '.join([rel,v,noun]),0)
            scores[v]=3*engine.affinity(m['poet'],[v],[noun])+2*math.sqrt(evidence)
        return scores
    m['role']=role
    return m


def motifs(m,e,i):
    for who,k in participants(e):
        if who not in VOICE: continue
        if e['kind']=='exile' and who!=e['actor']: continue
        if e['kind']!='faith' and who!=e['actor'] and e['actor'] in VOICE: continue
        scores=m['symbols'].get(k,{})
        for w,v in scores.items():
            yield dict(id=i,year=e['year'],kind=e['kind'],domain=k,owner=who,
                       word=w,strength=v/max(scores.values()))


def nominals(x):
    yield ('NN',x['word'],{'nmod:poss':('PRP$',VOICE[x['owner']],{})})
    yield ('NN',x['word'],{'det':('DT','the',{})})


def image(m,current,past,state):
    used=state['frequency']
    pool=[]
    for x,y in product(current,past):
        key=x['kind']+' '+y['kind']
        if key not in m['memory'] or x['word']==y['word']: continue
        recall=m['memory'][key]-.12*math.log1p(x['year']-y['year'])
        base=recall+.35*(x['owner']!=y['owner'])
        base+=sum(1.1*z['strength']-.85*used[z['word']] for z in (x,y))
        for a,b in ((x,y),(y,x)):
            left=m['role'](a['word'],'agent')
            right=m['role'](b['word'],'patient')
            best=None
            for v in left:
                s=left[v]+right[v]+min(left[v],right[v])-1.2*used[v]
                if s>0 and (best is None or s>best[0]): best=s,v
            if best: pool.append((base+best[0],a,b,best[1]))
    result=None
    for s,a,b,v in sorted(pool,key=lambda t:-t[0])[:60]:
        for subject,obj in product(nominals(a),nominals(b)):
            tree=('VBD',v,{'obj':obj,'nsubj':subject})
            words,trace=engine.syntax.linearize(m['syntax'],tree,surface=True)
            if not m['banned'].isdisjoint(engine.five(state['tail']+words)): continue
            score=s+.28*engine.lexical(m['poet'],words)-.15*words.count('the')
            score-=.09*abs(sum(map(engine.syllables,words))-7)
            if result is None or score>result[0]:
                result=score,words,dict(agent=a,patient=b,verb=v,trace=trace)
    if not result: return None
    score,words,line=result
    used.update(words)
    state['tail']=(state['tail']+words)[-4:]
    return dict(**line,text=' '.join(words).capitalize()+'.',score=round(score,6))
def run(m,events):
    state=dict(tail=[],last_image=False,used=set(),frequency=Counter())
    past=[]
    scenes=[]
    for i,raw in enumerate(events):
        people={raw['actor'],raw['target']}
        if people.isdisjoint(VOICE): continue
        e=visible(raw)
        current=list(motifs(m,e,i))
        if people==VOICE.keys():
            lines=[engine.decode(m,f,e['kind'],state) for f in engine.concepts(e)]
            scenes.append(dict(id=i,year=e['year'],kind=e['kind'],lines=lines,
                               image=image(m,current,past,state)))
        past.extend(current)
    return scenes


if __name__=='__main__':
    out=Path(sys.argv[1])
    m=prepare(out)
    row=json.loads(CASE.read_text())
    results={b:run(m,row[b]) for b in ('events','early_discovery')}
    (out/'performance.json').write_text(json.dumps(results,indent=2)+'\n')
    for k,scenes in results.items():
        print(k)
        for s in scenes:
            for line in s['lines']: print(s['year'],line['text'])
            if s['image']: print('  ',s['image']['text'])
