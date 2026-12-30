"""Continuous wear between dated events. State changes at use and transfer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'subtext'))
from render import *
from dataclasses import field

# Annual wear for objects in ordinary use, independently of scene frequency.
RATE=dict(cup=.012,lamp=.018,cloak=.036,letter=.022,answer=.025)
MARK=dict(cup='chipped',lamp='tarnished',cloak='worn',letter='faded',answer='yellow')

@dataclass
class Thing:
    uid:str
    kind:str
    made:float
    owner:str
    holder:str
    wear:float=0.
    uses:int=0
    repairs:int=0
    retired:float=None
    trail:list=field(default_factory=list)

    def move(self,t,owner,holder):
        assert self.retired is None
        self.owner,self.holder=owner,holder
        self.trail.append([t,owner,holder])

    def mark(self):
        if self.kind=='cloak' and self.repairs: return 'patched'
        return MARK[self.kind] if self.wear>=.28 else None


class World(House):
    def __init__(self,reader,writer,year):
        super().__init__()
        self.reader,self.writer=reader,writer
        self.t=year
        self.objects={}
        self.archive=[]
        self.state['cloak']='whole'
        self.filed=None
        for k in ('cup','cloak','lamp'):
            self.create(k,reader if k=='lamp' else writer)
        self.dead=False

    def create(self,k,owner):
        uid=f'{owner}:{self.t}:{k}:{len(self.archive)}'
        o=Thing(uid,k,self.t,owner,owner)
        o.move(self.t,owner,owner)
        self.objects[k]=o
        self.archive.append(o)
        if owner!=self.reader: o.move(self.t,owner,self.reader)

    def tick(self,t):
        assert t>=self.t
        dt=t-self.t
        if not dt: return
        for k,o in list(self.objects.items()):
            rate=RATE[k]
            if self.state[k] in ('hidden','shelf','folded','sealed'): rate*=.5
            if o.wear+dt*rate>=1:
                o.retired=self.t+(1-o.wear)/rate
                o.wear=1.
                del self.objects[k]
            else:
                o.wear+=dt*rate
                if k=='cloak' and o.wear>.45: self.state[k]='torn'
        self.t=t
        for k,(due,value) in list(getattr(self,'due',{}).items()):
            if due<=t:
                self.state[k]=value
                del self.due[k]

    def advance(self,t):
        # Split integration at scheduled changes so sampling cannot change wear.
        for due in sorted(set(v[0] for v in getattr(self,'due',{}).values())):
            if self.t<due<t: self.tick(due)
        self.tick(t)

    def event(self,e):
        self.advance(e['year'])
        k=e['kind']
        self.observe(k)
        if k=='letter':
            self.filed=self.t
            self.create('letter',self.writer)
            self.objects['letter'].move(self.t,self.reader,self.reader)
            self.create('answer',self.reader)
        if k=='loss':
            self.dead=True
            for o in self.objects.values():
                if o.owner==self.writer: o.move(self.t,'estate '+self.writer,o.holder)

    def inherit(self,e):
        self.advance(e['year'])
        name=e['actor']
        for o in self.objects.values():
            source=self.writer if o.owner=='estate '+self.writer else o.owner
            if source.split()[-1]!=name.split()[-1] or source==name: continue
            if o.kind=='letter':
                deed=e.get('deed') or {}
                if (deed.get('writer'),deed.get('filed'))!=(self.writer,self.filed): continue
            o.move(self.t,name,name)
            if o.kind=='cup': self.state['cup']='shelf'

    def item(self,a):
        return self.objects.get('letter' if a.item=='seal' else a.item)

    def available(self,person):
        for a in self.options():
            if a.item=='door':
                if person==self.reader: yield a
                continue
            o=self.item(a)
            if o and o.holder==person and (person==self.reader or o.owner==person):
                if person!=self.reader and a.item=='answer' and a.verb in ('began','finished'): continue
                yield a

    def use(self,a,person):
        assert a in self.available(person)
        o=self.item(a)
        self.apply(a)
        if not hasattr(self,'due'): self.due={}
        timers={'lit':('lamp',.001,'cold'),'opened':('door',.003,'shut'),
                'set':('cup',.01,'shelf')}
        self.due.pop(a.item,None)
        if a.verb in timers:
            k,delay,result=timers[a.verb]
            self.due[k]=(self.t+delay,result)
        if not o: return
        o.uses+=1
        if a.verb=='mended':
            o.repairs+=1
            o.wear=max(0.,o.wear-.34)
        else: o.wear=min(1.,o.wear+.025)
        if a.result=='blank' or o.wear>=1.:
            o.retired=self.t
            del self.objects[o.kind]


def vector(h,a,d,heir):
    x=features(d,h,a)
    o=h.item(a)
    wear=o.wear if o else 0
    age=min(1,(h.t-o.made)/25) if o else 0
    return x+[wear,age,wear*(a.motive=='repair'),age*d['grief'],
              float(heir and o is not None and o.kind=='letter'),float(heir and a.motive=='keep'),
              float(o is not None and o.repairs>0),float(a.item=='door')]


def successors(events,h,after=None):
    if after is None: after=h.t
    houses={n.split()[-1] for n in (h.reader,h.writer)}
    for e in events:
        if e['kind']=='legacy' and e['actor'].split()[-1] in houses and e['year']>after:
            year=e['year']
            return [x for x in events if x['kind']=='legacy' and x['year']==year and x['actor'].split()[-1] in houses]
    return []
