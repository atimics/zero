"""One private ledger per participant, advanced only by witnessed events."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reader'))
import samples
from samples import ROOT, replay, split, featured
from collections import defaultdict, Counter

class Self:
    def __init__(self,who):
        self.who=who
        self.history=[]
        self.relationships=defaultdict(list)
        self.beliefs={}
        self.estate=6
        self.dispute=0

    def observe(self,e):
        a,b,k,t=e['actor'],e['target'],e['kind'],e['year']
        if self.who not in (a,b): return
        def log(kind,x,y):
            relation=dict(year=t,kind=kind,actor=x,target=y)
            self.history.append(relation)
            self.relationships[y if self.who==x else x].append(relation)
        if k=='legacy':
            self.estate,self.dispute=e['estate'],e['dispute']
            log('contested' if self.dispute else 'poor' if self.estate<6 else 'secure',a,b)
        elif k=='letter':
            log(k,a,b)
            if self.who==b:
                self.beliefs[a]=e['belief']
                log('trust' if e['belief'] else 'doubt',b,a)
        elif k=='secret':
            # A public correction is observable at disclosure, never before.
            if self.who==a:
                self.beliefs[b]=e['truth']
                log('trust' if e['truth'] else 'doubt',a,b)
        elif k=='exile':
            log(k,a,a)
        elif k in ('love','marriage','peace','faith','war','blood','mercy','fire'):
            log(k,a,b)

    def plan(self,role,recipient):
        risk=self.dispute>0 or self.estate<6
        motive=('warn' if risk else 'shelter') if role=='future' else ('pardon' if risk else 'remember')
        # Keep the turn in a relationship, including both sides of a correction.
        def priority(i):
            e=self.history[i]
            other=e['target'] if e['actor']==self.who else e['actor']
            kin={r['kind'] for r in self.relationships[other]}
            conflict=kin & {'war','blood','fire'} and kin & {'marriage','love','peace'}
            k=e['kind']
            return (5 if k in ('poor','secure','contested','trust','doubt') else
                    4 if k=='letter' else 3 if conflict and k in ('war','love','blood','fire') else
                    2 if k!='faith' else 1,i)
        chosen=sorted(sorted(range(len(self.history)),key=priority,reverse=True)[:5])
        return [self.history[i] for i in chosen]+[dict(kind=motive,actor=self.who,target=recipient)]

def century(writer,events,case):
    people={}
    losses=defaultdict(list)
    books=[]
    def advance(s,today):
        for e in today:
            for who in dict.fromkeys((e['actor'],e['target'])):
                people.setdefault(who,Self(who)).observe(e)
            if e['kind']=='loss': losses[e['actor'].split()[-1]].append(e['actor'])
        if s.t not in (20,45,70,95): return
        for who in sorted(s.active.values()):
            past=losses[who.split()[-1]]
            dead=past[-1] if past else None
            if case==400 and s.t==95:
                if who=='Mera Rillbank': dead=None
                if who=='Corin Gannet': dead='Willem Gannet'
            role='dead' if dead else 'future'
            recipient=dead or 'unborn child'
            mind=people[who]
            plan=mind.plan(role,recipient)
            book=dict(author=who,recipient=recipient,role=role,year=s.t,
                      history=mind.history.copy(),beliefs=mind.beliefs.copy(),
                      estate=mind.estate,dispute=mind.dispute,plan=plan)
            writer.compose(book,s.people[who],case)
            book['uid']=s.publish(who,book['final']).uid
            books.append(book)
    shelf=replay(events,case,95,on_year=advance)
    return dict(books=books,reads={w:r.read for w,r in shelf.people.items()})
