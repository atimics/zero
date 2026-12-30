"""Render public negotiation actions from meaning and private projections."""
from minds import *
from meet import ch,exhibit

def money(n):
    return ('NN' if n==1 else 'NNS','coin' if n==1 else 'coins',
            {'nummod':('CD',('zero','one','two')[n],{})})

def evidence(i,c):
    if i==0: return dict(cloth='patched' if c[0] else 'worn')
    return dict(location='open' if c[0] else 'hidden',record=bool(c[3]))

def beliefs(m,p,i,c,h):
    vals=Counter()
    for o,v in p.posterior(i,c,h).items():
        for k,q in old.belief(m['table'],{**evidence(i,c),**evidence(1-i,o)}).items():
            vals[k]+=v*q
    return vals

def discussion(m,p,i,c,h,asked):
    # Contrast my estimate with what I expect the other side to believe.
    own=beliefs(m,p,i,c,h)
    theirs=Counter()
    for o,v in p.posterior(i,c,h).items():
        for k,q in beliefs(m,p,1-i,o,h).items(): theirs[k]+=v*q
    topic=max((k for k in own if k not in asked),
              key=lambda k:abs(own[k]-theirs[k])+.4*theirs[k]*(1-theirs[k]))
    return topic,dict(own),dict(theirs)

def realize(m,h,a):
    i=len(h)%2
    lines=[]
    if a.startswith('claim'):
        item,prop=('cloak','patched') if i==0 else ('letter','open')
        lines.append(surface(m,('JJ',prop,dict(nsubj=obj(item,"Willem's"),cop=('VBZ','be',{})))))
    if a.startswith(('ask','claim')):
        amount=int(a[-1])
        if i==0:
            lines.append(old.act(m,'pay',money(amount),recipient='me',imperative=True))
        elif amount:
            lines.append(old.act(m,'offer',money(amount),recipient='you'))
        else:
            lines.append(old.act(m,'pay',('NN','coin',{'det':('DT','a',{})}),modal='will',negative=True))
    elif a=='accept':
        lines.append(old.act(m,'accept',obj('offer','your')))
    elif a=='trial':
        lines.append(old.act(m,'summon',obj('judge'),modal='will'))
    elif a=='withdraw':
        lines.append(old.act(m,'withdraw',obj('claim','my')))
    elif a=='call':
        lines.append(old.act(m,'show',obj('letter' if i==0 else 'cloak'),recipient='me',imperative=True))
    return lines

def perform(m,p,players):
    cards=tuple(card(w,players[w]['private'],players[w]['goal']) for w in CAST)
    turns=[]
    plans=[]
    h=()
    asked=set()
    used=Counter()
    def say(i,lines):
        turns.append(dict(speaker=CAST[i],lines=lines))
    while legal(h):
        i=len(h)%2
        c=cards[i]
        plan=p.imagine(h,c)
        a=plan['action']
        if len(asked)<4 and a not in ('withdraw','call'):
            topic,own,theirs=discussion(m,p,i,c,h,asked)
            asked.add(topic)
            plan.update(topic=topic,own=own,imagined=theirs)
            say(i,[surface(m,clause(topic,ask=True),True)])
            q=beliefs(m,p,1-i,cards[1-i],h)[topic]
            say(1-i,[answer(m,topic,q,used)])
        plan['bluff']=a.startswith('claim') and not c[0]
        say(i,realize(m,h,a))
        plans.append(plan)
        h=h+(a,)
    if h[-1]=='call':
        j=len(h)%2
        k='cloak' if j==0 else 'letter'
        say(j,old.show(m,k,old.bundle(players[CAST[j]]['private'],k)))
    if h[-1]=='trial':
        for k,w in old.OWNER.items():
            say(CAST.index(w),old.show(m,k,old.bundle(players[w]['private'],k)))
    transfer,fee,caught=outcome(h,cards)
    return dict(turns=turns,plans=plans,actions=list(h),transfer=transfer,fee=fee,caught=caught)

if __name__=='__main__':
    out=Path(sys.argv[1])
    raw=json.load(gzip.open(out/'plans.gz'))
    p=Planner(raw['plans'])
    m=dict(syntax=raw['syntax'],table=raw['clues'],poet=raw['poet'])
    groups=json.loads((ROOT/'witness/performance.json').read_text())
    result={}
    for b in old.BRANCHES:
        result[b]=perform(m,p,old.profiles(groups[b]))
        print(b)
        for t in result[b]['turns']: print(t['speaker'],*(l['text'] for l in t['lines']))
    (out/'talk.json').write_text(json.dumps(result,indent=2)+'\n')
