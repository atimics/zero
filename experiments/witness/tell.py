"""Each decoder receives only one witness packet and an empty language history."""
from history import *
from copy import deepcopy
import re
engine=ch.engine
ROSE,WILLEM=VOICE


def prepare(out):
    m=json.load(gzip.open(out/'witness.gz'))
    m.update(banned=engine.blocklist(),images={k:[] for k in engine.CUES},allowed={})
    return m


def packets(m,events):
    pair=[e for e in events if {e['actor'],e['target']}==VOICE.keys()]
    letter=next(e for e in pair if e['kind']=='letter')
    # Reconstruct the old world only through Rose's last direct scene.
    source=ch.chronicle(m,[e for e in events if e['year']<=pair[-1]['year']])
    rose=dict(role='reader',scenes=[dict(year=s['year'],lines=s['lines']) for s in source])
    writer=dict(role='writer',facts=testimony(pair),creeds=next(e['creeds'] for e in pair if e['kind']=='faith'))
    result={ROSE:rose,WILLEM:writer}
    h=ch.World(ROSE,WILLEM,pair[0]['year'])
    for e,s in zip(pair,source,strict=True):
        h.event(ch.visible(e))
        if s['gesture']: h.use(ch.Act(**s['gesture']),ROSE)
    for e in ch.successors(events,h):
        person=e['actor']
        role='reader_heir' if family(person)==family(ROSE) else 'writer_heir'
        local=deepcopy(h)
        local.inherit(e)
        # Visible surfaces only. No previous action log, identity of repairer,
        # thoughts, hidden timestamps, other household or sibling style state.
        things={k:dict(state=local.state[k],mark=o.mark(),age=local.t-o.made)
                for k,o in local.objects.items() if o.owner==person}
        result[person]=dict(role=role,facts=inheritance(e,WILLEM,letter['year']),things=things)
    return result


def word(x):
    return ('PRP' if x in ('I','me','you') else 'NNP',x,{})


class Speech:
    def __init__(self,m):
        self.m=m
        self.tail=[]
        self.lines=[]
    def say(self,source,trees):
        best=None
        for tree in trees:
            tokens,trace=engine.syntax.linearize(self.m['syntax'],tree,surface=True)
            low=[t.lower() for t in tokens]
            if not self.m['banned'].isdisjoint(engine.five(self.tail+low)): continue
            score=engine.lexical(self.m['poet'],low)
            if best is None or score>best[0]: best=score,tokens,trace,low
        if best:
            _,tokens,trace,low=best
            self.tail=(self.tail+low)[-4:]
            text=' '.join(tokens)
            self.lines.append(dict(source=source,text=text[0].upper()+text[1:]+'.',trace=trace))
    def action(self,source,who,verbs,obj=None,recipient=None,place=None):
        edges={'nsubj':word(who)}
        if obj: edges['obj']=obj
        if recipient: edges['iobj']=word(recipient)
        if place: edges['obl']=place
        self.say(source,[('VBD',v,edges) for v in verbs])
    def thought(self,source,who,v,obj,confidence):
        # Attribute every reconstruction. Low and intermediate evidence
        # leaves the question open rather than asserting the complement.
        if confidence is None: heads=['knew']
        elif confidence>=.72: heads=['thought','believed']
        else: heads=['wondered']
        trees=[]
        for head in heads:
            inner=dict(nsubj=word(who),obj=obj,aux=word_aux(),
                       mark=('IN','whether' if head=='wondered' else 'that',{}))
            trees.append(('VBD',head,dict(nsubj=word('I'),ccomp=('VBN',v,inner))))
        self.say(source,trees)


def word_aux():
    return ('VBD','have',{})


def physical(s,p):
    # Rank only actions the successor can perform with visible possessions.
    opts=[]
    h=ch.House()
    for k,o in p['things'].items(): h.state[k]=o['state']
    for a in h.options():
        k='letter' if a.item=='seal' else a.item
        if k not in p['things'] or a.item=='door': continue
        if k=='answer' and a.verb in ('began','finished'): continue
        o=p['things'][k]
        wear=.5 if o['mark'] else 0.
        x=ch.features(ch.Mind().level,h,a)+[wear,min(1,o['age']/25),wear*(a.motive=='repair'),
            0.,float(k=='letter'),float(a.motive=='keep'),float(o['mark']=='patched'),0.]
        score=sum(w*v for w,v in zip(s.m['physical'],x))
        opts.append((score,a,o))
    if not opts: return
    _,a,o=max(opts,key=lambda z:z[0])
    obj=ch.nominal(a.item,{'your':"Willem's",'my':"Rose's"}.get(a.owner,'the'))
    if o['mark'] and a.item!='seal': obj[2]['amod']=('JJ',o['mark'],{})
    edges={'nsubj':obj} if a.subject=='item' else dict(nsubj=word('I'),obj=obj)
    if a.place: edges['obl']=ch.nominal(a.place,None if a.place=='dawn' else 'the',a.prep)
    s.say('own gesture',[('VBD',a.verb,edges)])


def tell(m,p):
    role=p['role']
    if role=='reader':
        return dict(lines=[dict(source=s['year'],text=t) for s in p['scenes'] for t in s['lines']])
    s=Speech(m)
    facts=p['facts']
    probs=infer(m['history'],role,facts)
    if role=='writer':
        for item in ('cup','cloak'):
            s.action('loan','I',['lent'],ch.nominal(item,'my'),'you')
        for person,faith in zip(('you','I'),p['creeds']):
            s.action('creed',person,['followed','served'],ch.nominal(faith))
        if facts['separation']: s.action('departure','you',['fled'])
        letter=('NN','letter',{'det':('DT','a',{})})
        s.action('correspondence','I',['sent','wrote'],letter,'you')
        s.action('own promise','I',['kept' if facts['kept'] else 'broke'],ch.nominal('promise','my'))
        if facts['punishment']: s.action('received','you',['punished'],word('me'))
        s.thought('doubt','you','doubted',word('me'),probs['doubt'])
        if facts['forgiveness']: s.action('received','you',['forgave'],word('me'))
    else:
        for k,o in p['things'].items():
            if k=='answer' and o['state']=='blank': continue
            obj=ch.nominal(k,{'letter':"Willem's",'cup':"Willem's",'cloak':"Willem's",'answer':"Rose's"}.get(k,'the'))
            if o['mark']: obj[2]['amod']=('JJ',o['mark'],{})
            s.action('inventory','I',['found','inherited'],obj)
        if facts['report'] is not None:
            s.thought('archive','Willem','kept' if facts['report'] else 'broken',ch.nominal('promise','his'),.8)
        prior=infer(m['history'],role,{})
        predicates=dict(punishment='punished',mercy='forgiven',affection='loved',doubt='doubted')
        # One informative update and one unresolved question.
        changed=max(probs,key=lambda k:abs(probs[k]-prior[k]))
        uncertain=min((k for k in probs if k!=changed),key=lambda k:abs(probs[k]-.5))
        for k in (changed,uncertain):
            s.thought(k,'Rose',predicates[k],word('Willem'),probs[k])
        physical(s,p)
    return dict(lines=s.lines,beliefs=probs)


if __name__=='__main__':
    out=Path(sys.argv[1])
    m=prepare(out)
    row=json.loads(CASE.read_text())
    result={}
    for b in BRANCHES:
        result[b]={}
        print(b)
        for person,p in packets(m,row[b]).items():
            text=tell(m,p)
            result[b][person]=dict(packet=p,**text)
            print(person)
            for l in text['lines']: print(l['text'])
    (out/'performance.json').write_text(json.dumps(result,indent=2)+'\n')
