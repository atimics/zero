"""Translate an object transition into dependency roles. Order comes from EWT."""
from house import *
import re

def prepare(out):
    m=json.load(gzip.open(out/'house.gz'))
    m.update(banned=engine.blocklist(),images={k:[] for k in engine.CUES},allowed={})
    return m


def nominal(word,det='the',case=None):
    edges={}
    if det=='the': edges['det']=('DT',det,{})
    elif det: edges['nmod:poss']=('PRP$',det,{})
    if case: edges['case']=('IN',case,{})
    return 'NN',word,edges


def project(m,a):
    obj=nominal(a.item,a.owner)
    edges={'nsubj':obj} if a.subject=='item' else {'obj':obj,'nsubj':('PRP','i',{})}
    if a.place:
        edges['obl']=nominal(a.place,None if a.place=='dawn' else 'the',a.prep)
    return engine.syntax.linearize(m['syntax'],('VBD',a.verb,edges),surface=True)


def perform(m,events):
    h=House()
    tail=[]
    used=Counter()
    results=[]
    for scene in run(m,events):
        h.observe(scene['kind'])
        lines=[l['text'] for l in scene['spoken'] if 'feeling' not in l]
        for line in lines: tail=(tail+re.findall('[a-z]+',line.lower()))[-4:]
        best=None
        for a in h.options():
            d=scene['acknowledged']
            x=features(d,h,a)
            logit=sum(w*v for w,v in zip(m['domestic'],x))
            words,trace=project(m,a)
            if not m['banned'].isdisjoint(engine.five(tail+words)): continue
            score=logit+.10*engine.lexical(m['poet'],words)-.8*used[a.verb]
            if best is None or score>best[0]: best=score,a,words,trace
        step=dict(id=scene['id'],year=scene['year'],kind=scene['kind'],
                  room=h.room,before=h.state.copy(),lines=lines,gesture=None)
        if best:
            score,a,words,trace=best
            lines.append(' '.join(words).capitalize()+'.')
            step.update(gesture=asdict(a),score=score,trace=trace)
            h.apply(a)
            used[a.verb]+=1
            tail=(tail+words)[-4:]
        step['after']=h.state.copy()
        results.append(step)
    return results


if __name__=='__main__':
    out=Path(sys.argv[1])
    m=prepare(out)
    row=json.loads(CASE.read_text())
    results={b:perform(m,row[b]) for b in BRANCHES}
    (out/'performance.json').write_text(json.dumps(results,indent=2)+'\n')
    for b,scenes in results.items():
        print(b)
        for s in scenes:
            for line in s['lines']: print(s['year'],line)
