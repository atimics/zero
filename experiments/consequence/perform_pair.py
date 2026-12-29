"""Match changes in prospects to changes in physical measurements."""
from learn import CASE,VOICE,BRANCHES,engine,visible,forecast,state,Path,json,sys,gzip
from physical import fit
from collections import Counter


def prepare(out):
    m=json.load(gzip.open(out/'model.gz'))
    m.update(banned=engine.blocklist(),images={k:[] for k in engine.CUES},allowed={},moves=fit())
    return m


def metaphor(m,changes,creeds,history,terminal):
    best=None
    for person,delta in changes.items():
        if not terminal and abs(delta)<.12: continue
        domain=creeds.get(person)
        for measurement in m['moves']:
            if measurement['domain']!=domain: continue
            v=measurement['verb']
            n=measurement['noun']
            # Recover a physical term associated with the measured domain.
            for w in (n,domain):
                for edge,det in [('det',('DT','the',{})),('nmod:poss',('PRP$',VOICE[person],{}))]:
                    tree=('VBD',v,{'nsubj':('NN',w,{edge:det})})
                    words,trace=engine.syntax.linearize(m['syntax'],tree,surface=True)
                    if not m['banned'].isdisjoint(engine.five(history['tail']+words)): continue
                    score=abs(delta)-4*abs(measurement['delta']-delta)
                    score+=.09*engine.lexical(m['poet'],words)+.18*(edge!='det')
                    score+=engine.affinity(m['poet'],[w],[v])-.23*history['used_verbs'][v]
                    if best is None or score>best[0]:
                        best=score,words,dict(person=person,delta=round(delta,6),
                            measurement=measurement,trace=trace,text=' '.join(words).capitalize()+'.')
    if best is None: return None
    _,words,img=best
    history['used_verbs'][img['measurement']['verb']]+=1
    history['tail']=(history['tail']+words)[-4:]
    return img


def run(m,events):
    history=dict(tail=[],last_image=False,used=set(),used_verbs=Counter())
    prefix=[]
    scenes=[]
    creeds={}
    # The test case fixes the addressee as the estate holder.
    reader,writer=VOICE
    for i,raw in enumerate(events):
        if raw['kind']=='legacy' and raw['actor'] in VOICE:
            creeds[raw['actor']]=raw['faith'].lower()
            if raw['actor']==writer: start=raw['estate']
        if {raw['actor'],raw['target']}!=VOICE.keys(): continue
        e=visible(raw)
        if e['kind']=='faith':
            creeds.update(zip((e['actor'],e['target']),map(str.lower,e['creeds'])))
        old,risk=forecast(m['outcomes'],state(prefix),start)
        prefix.append(e)
        new,p=forecast(m['outcomes'],state(prefix),start)
        lines=[engine.decode(m,f,e['kind'],history) for f in engine.concepts(e)]
        terminal=e['kind']=='loss'
        # At death compare realized estate with inheritance. Until then use
        # only revisions to expected wealth and probability of restraint.
        changes=({writer:(raw['estate']-start)/4} if terminal else
                 {writer:(new-old)/4,reader:(risk-p)/2})
        image=metaphor(m,changes,creeds,history,terminal)
        scenes.append(dict(id=i,year=e['year'],kind=e['kind'],lines=lines,image=image,
                           expected_estate=round(start+new,5),retaliation=round(p,5)))
    return scenes


if __name__=='__main__':
    out=Path(sys.argv[1])
    m=prepare(out)
    row=json.loads(CASE.read_text())
    results={b:run(m,row[b]) for b in BRANCHES}
    (out/'performance.json').write_text(json.dumps(results,indent=2)+'\n')
    for b,scenes in results.items():
        print(b)
        for s in scenes:
            for line in s['lines']: print(s['year'],line['text'])
            if s['image']: print('  ',s['image']['text'])
