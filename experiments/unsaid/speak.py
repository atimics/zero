"""Competing motives, private appraisal and selective disclosure."""
from policy import *
from types import SimpleNamespace
from copy import deepcopy
from affect import CASE,VOICE,BRANCHES,Mind,advance,visible,engine


def prepare(out):
    m=json.load(gzip.open(out/'unsaid.gz'))
    m.update(banned=engine.blocklist(),images={k:[] for k in engine.CUES},allowed={})
    return m


def policy(m,d,last,doubt):
    # Two perspectives on the same private state. Unobserved traits at midpoint.
    r=SimpleNamespace(war=0,last=last,love=round(40+55*d['longing']),
        trust=round(35+55*d['trust']-25*doubt),scar=int(d['guilt']>.12),
        secret=1,vow=0,jealous=round(65*d['resentment']),regret=round(65*d['guilt']),
        duty=50,stress=round(40*d['grief']),freedom=50)
    p=parallel.probs(m['acts'],features(r))
    closeness=p[1]+p[2]+p[3]+p[5]+.5*d['longing']+.3*d['trust']
    defense=p[0]+p[4]+.5*d['resentment']+.35*d['guilt']
    return dict(actions=dict(zip(parallel.ACT,p)),reach=closeness,guard=defense,
                conflict=min(closeness,defense)/(closeness+defense))


def appraise(prior,d,bias):
    # Attachment makes innocence attractive. Having punished someone
    # supplies an opposing incentive to see that punishment as justified.
    shift=2*d['longing']-5*d['guilt']-1.5*d['resentment']
    odds=math.log(prior/(1-prior))+bias*shift
    return 1/(1+math.exp(-odds))


def run(m,events,bias=1,open_gate=False):
    speaker,listener=VOICE
    minds=defaultdict(Mind)
    h=dict(tail=[],last_image=False,used=set(),verbs=Counter(),nouns=Counter())
    history=set()
    peak=Counter()
    prior=None
    certain=False
    last=0
    out=[]
    pending=[]
    for i,raw in enumerate(events):
        if {raw['actor'],raw['target']}!=VOICE.keys(): continue
        e=visible(raw)
        k=e['kind']
        before=minds[speaker].level.copy()
        advance(minds,e,m['affect']['means'])
        d=minds[speaker].level.copy()
        if k=='letter':
            key=evidence_key(history,e['belief'])
            c=m['belief'].get(key,m['belief']['*'])
            prior=c[1]/sum(c)
            last=parallel.ACT.index('write')
        if k=='secret':
            prior=float(e['truth'])
            certain=True
        subjective=prior if prior is None or certain else appraise(prior,d,bias)
        doubt=0 if prior is None else 1-subjective
        motives=policy(m,d,last,doubt)
        reach,guard=motives['reach'],motives['guard']
        # Self-exoneration suppresses acknowledged guilt without erasing
        # the original episode. An explicit correction ends rationalization.
        private=d.copy()
        if prior is not None and not certain:
            private['guilt']*=1-bias*doubt
        conflict=motives['conflict']
        threshold=.32+.54*guard-.25*reach
        spoken=[]
        withheld=[]
        for f in engine.concepts(e):
            trial=deepcopy(h)
            line=engine.decode(m,f,k,trial)
            salience=.5+max(abs(d[x]-before[x]) for x in d)
            if f.get('content'): salience+=.25
            if f['agent']==engine.VOICE: salience-=.28*d['guilt']+.2*doubt
            if f['predicate']=='punished': salience-=doubt
            if open_gate or salience>=threshold:
                h=trial
                spoken.append(line)
            else:
                withheld.append(line)
                pending.append((i,f))
        gone=e['actor'] if k=='loss' else None
        options=list(voice.changes(before,private,peak,gone))
        for x,v in d.items(): peak[x]=max(peak[x],v)
        trial=deepcopy(h)
        feeling=voice.utter(m,trial,options)
        if feeling:
            x=feeling['feeling']
            strength=max(private[x],before[x])
            value=strength+.4*reach-.5*guard-.4*conflict
            if open_gate or value>.26:
                spoken.append(feeling)
                h=trial
            else: withheld.append(feeling)
        # A withheld act can return as memory. Reuse its original meaning,
        # never convert a mistaken belief into an assertion.
        if pending and (certain or gone) and reach+conflict>guard:
            for pos,(origin,f) in reversed(list(enumerate(pending))):
                if origin==i or f.get('content') or f['agent']!=engine.VOICE: continue
                memory=dict(predicate='remember',agent=engine.VOICE,content=f)
                for words,trace in engine.project(m,memory):
                    w=[t.lower() for t in words]
                    if not m['banned'].isdisjoint(engine.five(h['tail']+w)): continue
                    h['tail']=(h['tail']+w)[-4:]
                    spoken.append(dict(recalled=origin,trace=trace,
                                       text=' '.join('I' if t=='i' else t for t in w)+'.'))
                    pending.pop(pos)
                    break
                break
        out.append(dict(id=i,year=e['year'],kind=k,evidence=prior,subjective=subjective,
                        motives=motives,affect=d,acknowledged=private,spoken=spoken,withheld=withheld))
        history.add(k)
        last=0
    return out


if __name__=='__main__':
    out=Path(sys.argv[1])
    m=prepare(out)
    row=json.loads(CASE.read_text())
    results={b:run(m,row[b]) for b in BRANCHES}
    (out/'performance.json').write_text(json.dumps(results,indent=2)+'\n')
    for b,scenes in results.items():
        print(b)
        for s in scenes:
            for line in s['spoken']: print(s['year'],line['text'])
