"""Annual dynastic simulation on exogenous native quarterly weather and diplomacy."""
from pathlib import Path
from collections import Counter
import json, random, sys

FAITH=['River','Hearth']
NAMES='Ansel Isolde Sera Tobin Vesper Brin Edric Etta Jonas Agnes Gillen Mera Corin Alma Ivor Rose Simon Nell Blaise Lyra Willem Maud'.split()
EXTRA='Briar Westmere Ashwell Millward Birch Songford Larkspur Gannet Woodcock Peverell Eastgate Nightwell'.split()


def native(root,key):
    rows=[line.split('\t') for line in (root/f'{key}.tsv').read_text().splitlines()]
    assert len(rows)==1604
    homes=[rows[i][6].split()[-1] for i in (0,1)]
    arms=[]
    for offset in (0,802):
        arms.append([(int(rows[offset+8*y][14]),sum(int(r[15]) for r in rows[offset+8*y:offset+8*y+8])//8)
                     for y in range(100)])
    return homes,arms


def simulate(case,names,weather,early=False):
    # Four houses have adult representatives. Inheritance passes to the next
    # adult representative every 25 years. Pairings change between generations.
    rng=random.Random(case+300)
    faith=[0,1,rng.randrange(2),rng.randrange(2)]
    wealth=[rng.randrange(3,10) for _ in names]
    claims=[0]*4
    archive=[None]*4
    actors=[]
    events=[]
    cast=rng.sample(NAMES,16)
    civil=0
    def event(kind,i,j,**facts):
        events.append(dict(year=y+1,kind=kind,actor=actors[i],target=actors[j],**facts))
    for y,(war,hunger) in enumerate(weather):
        g,t=divmod(y,25)
        # Draw by year, so an intervention cannot shift subsequent shocks.
        luck=random.Random(case*1000+y)
        if t==0:
            actors=[f'{n} {h}' for h,n in zip(names,cast[4*g:4*g+4])]
            ties=[-1]*4
            exile=[False]*4
            devout=[luck.randrange(8) for _ in names]
            affinity=[luck.randrange(3,10) for _ in names]
            pairs=[[(0,1),(2,3)],[(0,2),(1,3)],[(0,3),(1,2)]][g%3]
            for i in range(4):
                if g:
                    inherited=archive[i]
                    if inherited and not inherited['belief']:
                        affinity[i]=max(0,affinity[i]-2)
                    event('legacy',i,i,estate=wealth[i],dispute=claims[i],faith=FAITH[faith[i]],
                          deed=inherited.copy() if inherited else None)
        if civil: civil-=1
        if t!=24 and (war or hunger>8 or sum(claims)>12) and not civil and luck.random()<.16:
            civil=4
            event('war',0,1,cause='succession' if sum(claims)>12 else 'scarcity' if hunger>8 else 'border')
        if t==1:
            for i,j in pairs:
                if affinity[i]+affinity[j]>=8: event('love',i,j)
        for i,j in pairs:
            rival=faith[i]!=faith[j]
            if t==2 and rival: event('faith',i,j,creeds=[FAITH[faith[i]],FAITH[faith[j]]])
            if t==3:
                desire=affinity[i]+affinity[j]-rival*(devout[i]+devout[j])//2-3*war-3*bool(civil)
                if desire>=7:
                    ties[i]=j; ties[j]=i
                    event('marriage',i,j)
                    wealth[i]+=1; wealth[j]+=1
                else:
                    event('exile',i,j,reason='creed' if rival else 'courts')
                    exile[i]=True
            if t==5:
                # Private deed. An opposing house may circulate a false account.
                kept=(affinity[j]+int(ties[i]==j)*3+luck.randrange(6)>6+war)
                false=luck.random()<.45+.2*bool(civil)
                due=luck.randrange(8,23)
                archive[i]=dict(truth=kept,belief=kept!=false,writer=actors[j],filed=y+1,
                                open_at=7 if early else due)
                event('letter',j,i,**archive[i])
            b=archive[i]
            if b and t==b['open_at'] and b['filed']==25*g+6:
                if b['truth']!=b['belief']:
                    event('secret',i,j,truth=b['truth'],former=b['belief'],filed=b['filed'])
                    if b['truth'] and claims[i]>0:
                        event('mercy',i,j)
                        claims[i]-=1
                b['belief']=b['truth']
            if t==10 and not b['belief']:
                event('blood',i,j,justified=not b['truth'])
                claims[i]+=2
                wealth[j]=max(0,wealth[j]-2)
                if civil or war:
                    event('fire',i,j)
                    exile[j]=True
            if t==18 and ties[i]==j and not exile[i] and not exile[j]:
                event('peace',i,j)
            if t==23:
                event('loss',j,i,estate=wealth[j])
        if t==24:
            for i in range(4):
                if exile[i]: wealth[i]=max(0,wealth[i]-1)
                if claims[i] and devout[i]<3:
                    faith[i]=1-faith[i]
    return events


def generate(root,out):
    cache={k:native(root,k) for k in range(51000,51080)}
    with (out/'histories.jsonl').open('w') as f:
        for case in range(500):
            key=51000+case%64 if case<400 else 51064+(case-400)%16
            base,arms=cache[key]
            names=base+random.Random(case).sample(sorted(set(EXTRA)-set(base)),2)
            for arm in (0,1):
                events=simulate(case,names,arms[arm])
                dream=simulate(case,names,arms[arm],True)
                def decisions(es):
                    return {(e['year'],e['actor'],e['target'],e['kind']) for e in es
                            if e['kind'] in ('marriage','blood','exile','war','fire','peace')}
                diff=sorted(decisions(events)^decisions(dream))
                print(json.dumps(dict(case=case,native=key,arm=arm,houses=names,events=events,
                   early_discovery=dream,changed=diff),separators=(',',':')),file=f)


if __name__=='__main__':
    generate(*map(Path,sys.argv[1:]))
