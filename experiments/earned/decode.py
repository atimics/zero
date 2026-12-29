"""Decode the pair's history online. Keep figurative claims separate."""
from fit import engine,math,gzip,json,sys,Path
from collections import Counter

CASE=Path(__file__).resolve().parents[1]/'composition/case.jsonl'
VOICE={'Rose Rillbank':'my','Willem Gannet':'your'}
# Material associations and transitive affordances. No paired images.
LEX={
 'legacy':('land name','held bore sheltered'),
 'war':('hunger','ate consumed haunted'),
 'love':('heart','held carried sought'),
 'Hearth':('fire flame','warmed consumed lit'),
 'River':('river water','carried drowned swallowed'),
 'exile':('road dust','covered carried swallowed'),
 'letter':('ink seal','marked stained bound'),
 'blood':('debt price','claimed weighed measured'),
 'secret':('truth light','found pierced touched'),
 'mercy':('grace pardon','lifted washed freed'),
 'loss':('silence night','buried took covered')
}


def visible(e):
    f={k:e[k] for k in ('year','kind','actor','target')}
    if e['kind']=='letter': f.update(belief=e['belief'],truth=e['belief'])
    if e['kind']=='secret': f.update(truth=e['truth'])
    if e['kind']=='faith': f.update(creeds=e['creeds'])
    return f


def motifs(e,i):
    a,b=e['actor'],e['target']
    k=e['kind']
    if k=='faith': pairs=zip((a,b),e['creeds'])
    elif k=='war': pairs=[(b,k)]
    else: pairs=[(a,k)]
    for owner,domain in pairs:
        if owner not in VOICE or domain not in LEX: continue
        for word in LEX[domain][0].split():
            yield dict(id=i,year=e['year'],kind=k,domain=domain,owner=owner,word=word)


def noun(x):
    return ('NN',x['word'],{'nmod:poss':('PRP$',VOICE[x['owner']],{})})


def image(m,current,past,state):
    best=None
    poet=m['poet']
    used=state['frequency']
    for x in current:
        for y in past:
            key=x['kind']+' '+y['kind']
            if key not in m['memory']: continue
            recall=m['memory'][key]-.12*math.log1p(x['year']-y['year'])
            for a,b in ((x,y),(y,x)):
                for verb in LEX[a['domain']][1].split():
                    score=recall+.28*(a['owner']!=b['owner'])
                    for role,z in [('agent',a),('patient',b)]:
                        w=z['word']
                        score+=3*m['relations'].get(' '.join([role,verb,w]),0)
                        score+=2*engine.affinity(poet,[verb],[w])-.48*used[w]
                    tree=('VBD',verb,{'obj':noun(b),'nsubj':noun(a)})
                    words,trace=engine.syntax.linearize(m['syntax'],tree,surface=not m.get('archival_replay'))
                    if not m['banned'].isdisjoint(engine.five(state['tail']+words)): continue
                    score+=.23*engine.lexical(poet,words)-1.25*used[verb]
                    score-=.09*abs(sum(map(engine.syllables,words))-7)
                    if best is None or score>best[0]:
                        best=score,words,dict(agent=a,patient=b,verb=verb,trace=trace)
    if best is None: return None
    score,words,line=best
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
        current=list(motifs(e,i))
        if people==VOICE.keys():
            lines=[engine.decode(m,f,e['kind'],state) for f in engine.concepts(e)]
            scenes.append(dict(id=i,year=e['year'],kind=e['kind'],lines=lines,
                               image=image(m,current,past,state)))
        past.extend(current)
    return scenes


def prepare(out):
    m=json.load(gzip.open(out/'earned.gz'))
    m.update(banned=engine.blocklist(),images={k:[] for k in engine.CUES},allowed={})
    return m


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
