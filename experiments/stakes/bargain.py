"""Turn-taking between two privately informed heirs."""
import runpy
from pathlib import Path
_training=runpy.run_path(str(Path(__file__).with_name("learn.py")))
globals().update({k:v for k,v in _training.items() if not k.startswith("_")})
from meet import surface,pron,name,obj,clause,answer,exhibit,prepare
from copy import deepcopy

LABEL={'letter':'letter','cloak':'cloak','archive':'record'}
OTHER={A:B,B:A}

def load(out):
    raw=json.load(gzip.open(out/'stakes.gz'))
    return dict(values=raw['values'],table=raw['clues'],syntax=raw['syntax'],poet=raw['poet'])

def profiles(group):
    views=packets(group)
    return {w:dict(private=views[w],goal=motives(w,group[who]['packet']['facts']))
            for w,who in zip(OWN,['Mera Rillbank','Corin Gannet'])}

def act(m,v,item,tense='VBP',modal=None,negative=False,ask=False,recipient=None,imperative=False):
    edges={'obj':item}
    if not imperative: edges['nsubj']=pron('you' if ask else 'I')
    if modal: edges['aux']=('MD',modal,{})
    if negative: edges['advmod']=('RB','not',{})
    if recipient: edges['iobj']=pron(recipient)
    return surface(m,('VB' if modal or imperative else tense,v,edges),ask)

def show(m,k,x):
    if k=='archive':
        if x['record'] is None: return [act(m,'have',obj('record'),modal='do',negative=True)]
        tree=clause('promise',embedded=True)
        if not x['record']: tree=('VBD','broke',tree[2])
        return [surface(m,('VBZ','says',dict(nsubj=obj('record'),ccomp=tree)))]
    lines=[exhibit(m,x)[0]]
    status=x['location'] if k=='letter' else x['damage']
    if status!='hidden':
        lines.append(surface(m,('JJ',status,dict(nsubj=pron('it'),cop=('VBZ','be',{})))))
    return lines

def decide(m,w,profile,k,public,suspicion):
    x,g=profile['private'],profile['goal']
    gain=estimate(m['values'],context(w,x,k,public),g)
    # Refusing costs credibility. Suspicion of exploitation makes candour costly.
    return gain+.18-.32*suspicion

def settle(m,goals,public):
    p=belief(m['table'],public)
    win=ruling(p,public)
    balances={w:g['estate'] for w,g in goals.items()}
    balances['court']=0
    if win:
        transfer=min(2,balances[A])
        balances[A]-=transfer
        balances[B]+=transfer
    else:
        fee=min(1,balances[B])
        balances[B]-=fee
        balances['court']+=fee
    return dict(upheld=win,balances=balances,public_belief=p)

def play(m,players,force=False):
    public={}
    turns=[]
    decisions=[]
    used=Counter()
    suspicion={A:0,B:0}
    asked=set()
    def prob(w):
        return belief(m['table'],{**players[w]['private'],**public})
    def say(w,lines,share=None):
        listener=OTHER[w]
        before=prob(listener)
        if share:
            assert all(players[w]['private'][k]==v for k,v in share.items())
            public.update(share)
        turns.append(dict(speaker=w,lines=lines,listener_before=before,
                          listener_after=prob(listener),disclosed=share or {}))
    def challenge(w,topics):
        available=[k for k in topics if k not in asked]
        if not available: return
        # Ask about the strongest disparity between private and common evidence.
        own=prob(w)
        common=belief(m['table'],public)
        topic=max(available,key=lambda k:abs(own[k]-common[k])+.2*own[k]*(1-own[k]))
        asked.add(topic)
        say(w,[surface(m,clause(topic,ask=True),True)])
        other=OTHER[w]
        say(other,[answer(m,topic,prob(other)[topic],used)])
    outstanding=list(OWNER)
    requester=B
    while outstanding:
        choices=[k for k in outstanding if OWNER[k]!=requester]
        if not choices:
            requester=OTHER[requester]
            continue
        # The physical letter precedes a request to unseal its archive.
        k=choices[0]
        outstanding.remove(k)
        w=OWNER[k]
        request=[]
        if not turns:
            request.append(act(m,'pledged',obj('bond','my'),'VBD'))
        if suspicion[requester]:
            request.append(act(m,'show',obj(LABEL[k]),recipient='me',imperative=True))
        else:
            request.append(act(m,'show',obj(LABEL[k]),modal='will',ask=True,recipient='me'))
        say(requester,request)
        delta=decide(m,w,players[w],k,public,suspicion[w])
        release=force or delta>=0
        decisions.append(dict(owner=w,item=k,margin=delta,release=release,public=dict(public)))
        if release:
            x=bundle(players[w]['private'],k)
            say(w,show(m,k,x),x)
        else:
            goal=players[w]['goal']
            item=obj('land' if goal['need']>1 else 'name','my')
            lines=[act(m,'risk',item,modal='will',negative=True),
                   act(m,'keep',obj(LABEL[k]),modal='will')]
            say(w,lines)
            suspicion[requester]+=1
        challenge(requester,['punishment','doubt','mercy'])
        if suspicion[requester]>=2:
            say(requester,[act(m,'end',obj('hearing'),modal='will')])
            break
        requester=w
    result=settle(m,{w:p['goal'] for w,p in players.items()},public)
    if max(suspicion.values())<2:
        challenge(A,['affection','mercy'])
        loser=A if result['upheld'] else B
        item=obj('field' if loser==A else 'bond','my')
        say(loser,[act(m,'lost',item,'VBD')])
    return dict(turns=turns,decisions=decisions,result=result,
                final={w:prob(w) for w in OWN},private=players)

if __name__=='__main__':
    out=Path(sys.argv[1])
    m=load(out)
    groups=json.loads((ROOT/'witness/performance.json').read_text())
    result={}
    for b in BRANCHES:
        result[b]=play(m,profiles(groups[b]))
        print(b)
        for t in result[b]['turns']: print(t['speaker'],*(l['text'] for l in t['lines']))
    (out/'hearing.json').write_text(json.dumps(result,indent=2)+'\n')
