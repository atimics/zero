"""A finite dialogue policy over private evidence. No access to the narrator."""
from reconstruct import *
import re

VERBS={'doubt':('doubt','doubted'),'mercy':('forgive','forgave'),
       'punishment':('punish','punished'),'affection':('love','loved'),
       'promise':('keep','kept')}
A,B=OWN

def prepare(path):
    m=json.load(gzip.open(path/'dialogue.gz'))
    return dict(table=m['clues'],syntax=m['syntax'],poet=m['poet'])

def packets(group):
    letter=group['Mera Rillbank']['packet']
    cloak=group['Corin Gannet']['packet']
    clues=inspect(letter['things']['letter'],cloak['things']['cloak'],letter['facts']['report'])
    return {who:{k:clues[k] for k in keys} for who,keys in OWN.items()}

def name(w): return ('NNP',w,{})
def pron(w): return ('PRP',w,{})
def obj(w,owner='the',mark=None):
    node=ch.nominal(w,owner)
    if mark: node[2]['amod']=('JJ',mark,{})
    return node

def clause(topic,ask=False,embedded=False,anaphora=False):
    actor,target=(name('Willem'),obj('promise','his')) if topic=='promise' else (name('Rose'),name('Willem'))
    if anaphora and topic!='promise': actor,target=pron('she'),pron('him')
    edges=dict(nsubj=actor,obj=target)
    if ask: edges['aux']=('VBD','do',{})
    if embedded: edges['mark']=('IN','that',{})
    return ('VB' if ask else 'VBD',VERBS[topic][int(not ask)],edges)

def question(m,tree):
    # Use the most frequent attested order satisfying auxiliary inversion.
    pos,v,edges=tree
    key=pos+'|'+' '.join(sorted(['@',*edges]))
    orders=m['syntax']['rules'][key]
    choices=[s for s in orders if s.split().index('aux')<s.split().index('nsubj')]
    chosen=max(choices,key=orders.get)
    sub=dict(m['syntax'],rules={**m['syntax']['rules'],key:{chosen:orders[chosen]}})
    # Restrict the root to the selected POS backoff. Keep child rules intact.
    for level in (pos+'/root',pos+'/root/'+v):
        sub['rules'].pop(level+'|'+key.split('|')[1],None)
    return ch.engine.syntax.linearize(sub,tree,surface=True)

def surface(m,tree,ask=False):
    words,trace=question(m,tree) if ask else ch.engine.syntax.linearize(m['syntax'],tree,surface=True)
    line=' '.join(words)
    return dict(text=line[0].upper()+line[1:]+('?' if ask else '.'),trace=trace)

def answer(m,topic,p,used,anaphora=True):
    if .32<p<.68:
        return surface(m,('VB','know',dict(nsubj=pron('I'),aux=('VBP','do',{}),advmod=('RB','not',{}))))
    options=[]
    for verb in (['think','believe'] if p>=.68 else ['doubt']):
        tree=('VBP',verb,dict(nsubj=pron('I'),ccomp=clause(topic,embedded=True,anaphora=anaphora)))
        line=surface(m,tree)
        score=ch.engine.lexical(m['poet'],line['text'][:-1].lower().split())-used[verb]
        options.append((score,verb,line))
    _,v,line=max(options,key=lambda t:t[0])
    used[v]+=1
    return line

def exhibit(m,x):
    if 'paper' in x:
        edges=dict(nsubj=pron('I'),obj=obj('letter',"Willem's",x['paper']))
        if x['location']=='hidden': edges['obl']=ch.nominal('drawer','the','in')
        return surface(m,('VBD','found',edges)),{k:x[k] for k in ('paper','location') if k!='location' or x[k]=='hidden'}
    edges=dict(nsubj=pron('I'),obj=obj('cloak',"Willem's",x['cloth']))
    return surface(m,('VBD','brought',edges)),{'cloth':x['cloth']}

def exchange(m,private):
    from copy import deepcopy
    known=deepcopy(private)
    table=m['table']
    turns=[]
    used=Counter()
    def estimate(w): return belief(table,known[w])
    def say(w,lines,topic,share=None):
        other=B if w==A else A
        old=estimate(other)
        if share:
            assert all(private[w][k]==v for k,v in share.items())
            known[other].update(share)
        turns.append(dict(speaker=w,lines=lines,topic=topic,shared=share or {},
                          listener_before=old,listener_after=estimate(other)))
    def ask(w,t): say(w,[surface(m,clause(t,ask=True),True)],t)
    def reply(w,t): say(w,[answer(m,t,estimate(w)[t],used,turns[-1]['topic']==t)],t)
    remaining=list(TOPICS)
    # Start from the largest revision relative to what the public knows.
    prior=belief(table,{})
    def salient(w):
        p=estimate(w)
        return max(remaining,key=lambda k:abs(p[k]-prior[k]))
    def curious(w):
        p=estimate(w)
        return min(remaining,key=lambda k:abs(.5-p[k]))
    first=salient(A)
    remaining.remove(first)
    line,show=exhibit(m,private[A])
    say(A,[line,surface(m,clause(first,ask=True),True)],first,show)
    line,show=exhibit(m,private[B])
    say(B,[answer(m,first,estimate(B)[first],used),line],first,show)
    # Probe the limits of attribution when there is evidence of a repair.
    if known[A]['cloth']=='patched':
        say(A,[surface(m,('VBD','mended',dict(nsubj=('WP','who',{}),obj=pron('it'))))],'repair')
        turns[-1]['lines'][0]['text']=turns[-1]['lines'][0]['text'][:-1]+'?'
        say(B,[answer(m,'repair',.5,used)],'repair')
    ask(B,'promise')
    record=private[A]['record']
    if record is not None:
        embedded=clause('promise',embedded=True)
        if not record: embedded=('VBD','broke',embedded[2])
        say(A,[surface(m,('VBZ','says',dict(nsubj=obj('record'),ccomp=embedded)))],
            'promise',{'record':record})
    else: say(A,[answer(m,'promise',.5,used)],'promise')
    # Report physical state separately from the owner's interpretation.
    if private[B]['damage']=='torn':
        say(B,[surface(m,('JJ','torn',dict(nsubj=obj('cloak'),cop=('VBZ','be',{}))))],'damage',{'damage':'torn'})
    if private[A]['location']=='open':
        say(A,[surface(m,('JJ','open',dict(nsubj=obj('letter'),cop=('VBZ','be',{}))))],
            'location',{'location':'open'})
    if abs(estimate(B)[first]-turns[0]['listener_after'][first])>.15:
        reply(B,first)
    w=A if turns[-1]['speaker']==B else B
    while remaining:
        t=curious(w)
        remaining.remove(t)
        ask(w,t)
        w=B if w==A else A
        reply(w,t)
    return dict(turns=turns,final={w:estimate(w) for w in OWN})

if __name__=='__main__':
    path=Path(sys.argv[1])
    m=prepare(path)
    witnesses=json.loads((ROOT/'witness/performance.json').read_text())
    out={}
    for b in BRANCHES:
        out[b]=exchange(m,packets(witnesses[b]))
        print(b)
        for turn in out[b]['turns']:
            print(turn['speaker'],*(l['text'] for l in turn['lines']))
    (path/'conversation.json').write_text(json.dumps(out,indent=2)+'\n')
