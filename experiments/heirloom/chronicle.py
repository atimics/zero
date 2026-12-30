"""Rose's direct scenes, then follow her objects into the recorded households."""
from world import *


def load_model(out):
    m=json.load(gzip.open(out/'world.gz'))
    m.update(banned=engine.blocklist(),images={k:[] for k in engine.CUES},allowed={})
    return m


def realize(m,h,a,person):
    heir=person!=h.reader
    thing=h.item(a)
    det=a.owner
    if heir and det!='the':
        source=h.writer if det=='your' else h.reader
        det=source.split()[0]+"'s"
    obj=nominal(a.item,det)
    if thing and thing.mark() and a.item!='seal':
        obj[2]['amod']=('JJ',thing.mark(),{})
    subject=('NNP',person.split()[0],{}) if heir else ('PRP','i',{})
    edges={'nsubj':obj} if a.subject=='item' else {'obj':obj,'nsubj':subject}
    if a.place:
        edges['obl']=nominal(a.place,None if a.place=='dawn' else 'the',a.prep)
    return engine.syntax.linearize(m['syntax'],('VBD',a.verb,edges),surface=True)


def snapshot(h):
    return {k:dict(uid=o.uid,age=h.t-o.made,wear=round(o.wear,6),owner=o.owner,
                   holder=o.holder,state=h.state[k],repairs=o.repairs) for k,o in h.objects.items()}


def chronicle(m,events):
    reader,writer=VOICE
    scenes=run(m,events)
    if not scenes: return []
    h=World(reader,writer,scenes[0]['year'])
    tail=[]
    used=Counter()
    result=[]
    def visit(person,d,lines,kind):
        nonlocal tail
        for line in lines: tail=(tail+re.findall('[a-z]+',line.lower()))[-4:]
        step=dict(year=h.t,kind=kind,person=person,before=snapshot(h),lines=lines,gesture=None)
        best=None
        for a in h.available(person):
            words,trace=realize(m,h,a,person)
            low=[w.lower() for w in words]
            if not m['banned'].isdisjoint(engine.five(tail+low)): continue
            x=vector(h,a,d,person!=reader)
            score=sum(w*v for w,v in zip(m['physical'],x))
            score+=.10*engine.lexical(m['poet'],low)-.8*used[a.verb]
            if best is None or score>best[0]: best=score,a,words,trace
        if best:
            score,a,words,trace=best
            text=' '.join(words)
            lines.append(text[0].upper()+text[1:]+'.')
            tail=(tail+[w.lower() for w in words])[-4:]
            used[a.verb]+=1
            step.update(gesture=asdict(a),trace=trace,score=score)
            h.use(a,person)
        step['after']=snapshot(h)
        result.append(step)
    for s in scenes:
        h.event(visible(events[s['id']]))
        visit(reader,s['acknowledged'],[l['text'] for l in s['spoken'] if 'feeling' not in l],s['kind'])
    if h.dead:
        for e in successors(events,h):
            h.inherit(e)
            visit(e['actor'],Mind().level,[],'legacy')
    return result


if __name__=='__main__':
    out=Path(sys.argv[1])
    m=load_model(out)
    row=json.loads(CASE.read_text())
    results={b:chronicle(m,row[b]) for b in BRANCHES}
    (out/'performance.json').write_text(json.dumps(results,indent=2)+'\n')
    for b,scenes in results.items():
        print(b)
        for s in scenes:
            for line in s['lines']: print(s['year'],line)
