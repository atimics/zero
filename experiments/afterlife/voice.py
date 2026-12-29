"""One dramatic voice. Personal state never overrides historical facts."""
from affect import *
from itertools import product

# Lexical alternatives for semantic changes. No ordered strings.
WORDS={'trust':['trust','faith'],'guilt':['guilt','remorse'],'resentment':['anger','wrath'],
       'longing':['longing','desire'],'grief':['grief','sorrow']}
VERBS={'rise':['grew','rose','stirred'],'fall':['faded','waned','sank'],
       'end':['broke','died'],'return':['returned','woke','rose'],
       'persist':['remained','endured','lived'],'survive':['outlived','survived']}


def prepare(out):
    m=json.load(gzip.open(out/'mind.gz'))
    m.update(banned=engine.blocklist(),images={k:[] for k in engine.CUES},allowed={})
    return m


def changes(before,after,peak,departed):
    for k,v in after.items():
        u=before[k]
        if v-u>.13:
            yield k,'return' if u<peak[k]-.07 else 'rise',v-u,None
        if u-v>.13: yield k,'end' if v<.04 else 'fall',u-v,None
        if min(v,u)>.23:
            yield k,'persist',min(v,u)*.72,None
            if departed: yield k,'survive',.6+min(v,u),departed
            for other in before:
                if before[other]>.14 and after[other]<.04:
                    yield k,'survive',min(v,u)+.22,other


def noun(w):
    return ('NN',w,{'nmod:poss':('PRP$','my',{})})


def utter(m,h,options):
    best=None
    for k,transition,weight,obj in options:
        objects=[None] if not obj else ([('PRP','you',{})] if obj in VOICE
                                        else [noun(w) for w in WORDS[obj]])
        for w,v,target in product(WORDS[k],VERBS[transition],objects):
            edges={'nsubj':noun(w)}
            if target: edges['obj']=target
            words,trace=engine.syntax.linearize(m['syntax'],('VBD',v,edges),surface=True)
            if not m['banned'].isdisjoint(engine.five(h['tail']+words)): continue
            score=weight+.1*engine.lexical(m['poet'],words)+engine.affinity(m['poet'],[w],[v])
            score-=.24*h['verbs'][v]+.1*h['nouns'][w]
            if best is None or score>best[0]:
                best=score,words,w,v,dict(feeling=k,change=transition,object=obj,trace=trace,
                                         text=' '.join(words).capitalize()+'.')
    if best is None: return None
    _,words,w,v,line=best
    h['tail']=(h['tail']+words)[-4:]
    h['verbs'][v]+=1
    h['nouns'][w]+=1
    return line


def run(m,events,echo=True):
    minds=defaultdict(Mind)
    h=dict(tail=[],last_image=False,used=set(),verbs=Counter(),nouns=Counter())
    speaker,listener=VOICE
    peak=Counter()
    out=[]
    model=m['affect']
    for i,raw in enumerate(events):
        if {raw['actor'],raw['target']}!=VOICE.keys(): continue
        e=visible(raw)
        before=minds[speaker].level.copy()
        advance(minds,e,model['means'],echo)
        after=minds[speaker].level.copy()
        lines=[engine.decode(m,f,e['kind'],h) for f in engine.concepts(e)]
        gone=e['actor'] if e['kind']=='loss' else None
        options=list(changes(before,after,peak,gone))
        # No reflection on a quiet turn except when an old feeling endures
        # through another person's act or a decision to grant mercy.
        if not gone and e['kind']!='mercy':
            options=[x for x in options if x[1]!='persist']
        reflection=utter(m,h,options)
        for k,v in after.items(): peak[k]=max(peak[k],v)
        decision={}
        if e['kind'] in ('letter','secret'):
            task='peace' if e['kind']=='letter' else 'mercy'
            decision[task]=predict(model['heads'][task]['persistent'],after)
        out.append(dict(id=i,year=e['year'],kind=e['kind'],lines=lines,
                        feelings={p:minds[p].level.copy() for p in VOICE},
                        reflection=reflection,forecast=decision))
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
            for line in s['lines']: print(s['year'],line['text'])
            if s['reflection']: print('  ',s['reflection']['text'])
