"""A branch-local ledger of physical volumes and incremental reader memory."""
from pathlib import Path
import sys, re, hashlib, random, json
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'heirloom'))
from world import Thing

WORKS={'Sonnets':('shakespeare',60,2838),'Innocence':('blake',32,562),
       'Experience':('blake',562,1284),'Household Gods':('crowley',3504,4483),
       'Tannhäuser':('crowley',380,3367)}

@lru_cache(None)
def pages(title):
    author,start,end=WORKS[title]
    path=ROOT.parent/'corpus'/(author+'.txt')
    text='\n'.join(path.read_text().splitlines()[start:end])
    if title=='Sonnets':
        seq=re.split(r'(?m)^[ \t]*\d+[ \t]*$',text)[1:]
        assert len(seq)==154
    else:
        seq=[]
        for para in re.split(r'\n\s*\n',text.strip()):
            if not seq or len(seq[-1].split())>=140: seq.append(para)
            else: seq[-1]+='\n\n'+para
    return tuple(s.strip() for s in seq)

@lru_cache(None)
def tokens(title,page):
    return tuple(re.findall("[a-z]+",pages(title)[page].lower()))

@dataclass
class Volume(Thing):
    title:str=''
    leaves:list=field(default_factory=list)
    parent:str=None
    notes:list=field(default_factory=list)
    author:str=None
    lines:tuple=()
    margins:list=field(default_factory=list)

    def text(self,p):
        if p not in self.leaves: raise ValueError('missing page')
        return self.lines[p] if self.author else pages(self.title)[p]

    def mark(self):
        return 'frayed' if self.wear>=.28 else None

@dataclass
class Reader:
    entered:int
    words:Counter=field(default_factory=Counter)
    pairs:Counter=field(default_factory=Counter)
    read:list=field(default_factory=list)
    def learn(self,b,p,t):
        seq=list(tokens(b.title,p)) if not b.author else re.findall("[a-z]+",b.text(p).lower())
        for _,_,leaf,line in b.margins:
            if leaf==p: seq.extend(re.findall("[a-z]+",line.lower()))
        self.words.update(seq)
        self.pairs.update(zip(seq,seq[1:]))
        self.read.append((t,b.uid,p))

class Shelf:
    def __init__(self,access=True):
        self.books={}
        self.people={}
        self.active={}
        self.log=[]
        self.t=0
        self.access=access

    def advance(self,t):
        if t<self.t: raise ValueError('time reversal')
        for b in self.books.values():
            if b.retired is not None: continue
            b.wear+=.006*(t-self.t)
            if b.wear>=1:
                b.retired=t
                self.log.append((t,'decay',b.uid))
        self.t=t

    def enter(self,name):
        house=name.split()[-1]
        if self.active.get(house)==name: return
        if name in self.people: raise ValueError('duplicate identity')
        self.active[house]=name
        self.people[name]=Reader(self.t)
        self.log.append((self.t,'enter',name))
        for b in self.live():
            if b.owner.split()[-1]==house:
                self.move(b,name,name,'inherit')

    def live(self):
        return [b for b in self.books.values() if b.retired is None]

    def move(self,b,owner,holder,kind):
        b.move(self.t,owner,holder)
        self.log.append((self.t,kind,b.uid,owner,holder))

    def bind(self,title,who,source=None):
        if who not in self.active.values(): raise ValueError('no binder')
        if source is not None:
            self.check(who,source)
            if title!=source.title: raise ValueError('edition mismatch')
        leaves=list(source.leaves) if source else list(range(len(pages(title))))
        uid=f'vol-{len(self.books)}'
        b=Volume(uid,'book',self.t,who,who,title=title,leaves=leaves,
                 parent=source.uid if source else None)
        if source:
            b.author,b.lines=source.author,source.lines
            b.margins=[note for note in source.margins if note[2] in leaves]
        self.books[uid]=b
        self.move(b,who,who,'copy' if source else 'bind')
        return b

    def publish(self,who,lines):
        if who not in self.active.values() or not lines: raise ValueError('no author or pages')
        uid=f'vol-{len(self.books)}'
        b=Volume(uid,'book',self.t,who,who,title=uid,author=who,lines=tuple(lines),
                 leaves=list(range(len(lines))))
        self.books[uid]=b
        self.move(b,who,who,'publish')
        return b

    def annotate(self,who,b,p,line):
        self.check(who,b)
        if p not in b.leaves or not any(uid==b.uid and page==p
                for _,uid,page in self.people[who].read):
            raise ValueError('unread or missing page')
        b.margins.append((self.t,who,p,line))
        self.log.append((self.t,'annotate',who,b.uid,p,line))

    def check(self,who,b):
        if (self.books.get(b.uid) is not b or b.retired is not None or
            who not in self.active.values() or b.holder!=who):
            raise ValueError('inaccessible copy')

    def lend(self,b,who,to):
        self.check(who,b)
        if b.owner!=who or to not in self.active.values(): raise ValueError('loan')
        self.move(b,who,to,'lend')

    def damage(self,b):
        if b.retired is not None: return
        lost=b.leaves[::2]
        b.leaves=b.leaves[1::2]
        b.wear+=.36
        if not b.leaves or b.wear>=1: b.retired=self.t
        self.log.append((self.t,'fire',b.uid,lost))

    def read(self,who,b,p):
        self.check(who,b)
        if p not in b.leaves: raise ValueError('missing page')
        if not self.access: return
        self.people[who].learn(b,p,self.t)
        b.uses+=1
        b.wear+=.001
        self.log.append((self.t,'read',who,b.uid,p))
        if b.wear>=1: b.retired=self.t

def replay(events,seed,until=76,access=True,lose_copies=False,*,on_year=None,shelf=None):
    s=Shelf(access) if shelf is None else shelf
    titles=list(WORKS)
    random.Random(seed).shuffle(titles)
    yearly=defaultdict(list)
    for e in events:
        if e['year']<=until: yearly[e['year']].append(e)
    for year in range(1,until+1):
        s.advance(year)
        for b in s.live():
            if b.owner!=b.holder and b.trail[-1][0]<year:
                s.move(b,b.owner,b.owner,'return')
        for e in yearly[year]:
            kind=e['kind']
            for name in dict.fromkeys([e['actor'],e['target']]):
                house=name.split()[-1]
                if kind=='legacy' or (house not in s.active and name not in s.people):
                    s.enter(name)
                    if year<=25: s.bind(titles[len(s.people)-1],name)
            actor,target=e['actor'],e['target']
            if kind=='loss':
                s.active.pop(actor.split()[-1],None)
                for b in s.live():
                    if b.owner==actor: s.move(b,'estate '+actor,'estate '+actor,'loss')
                    elif b.holder==actor: s.move(b,b.owner,b.owner,'return')
            if kind=='fire':
                for b in s.live():
                    if b.holder==actor: s.damage(b)
            if kind in ('marriage','mercy','secret'):
                stock=[b for b in s.live() if b.owner==b.holder==actor]
                if kind=='mercy' and not stock:
                    stock=[b for b in s.live() if b.owner==actor and b.holder==target]
                    if stock: s.move(stock[0],actor,actor,'return')
                if stock and target in s.active.values():
                    if kind=='mercy':
                        copy=s.bind(stock[0].title,actor,stock[0])
                        s.move(copy,target,target,'gift')
                    else: s.lend(stock[0],actor,target)
        if lose_copies and year==until:
            for b in s.live():
                if b.parent:
                    b.retired=year
                    s.log.append((year,"lost",b.uid))
        # A short reading season follows entry, then every fifth year.
        for who in s.active.values():
            reader=s.people[who]
            for b in s.live():
                if b.holder!=who: continue
                if b.owner==who and year-reader.entered>0 and year%5: continue
                # A surviving bookmark directs the next reader to the same page.
                marks=[p for _,_,p in b.notes if p in b.leaves]
                start=b.leaves.index(marks[-1]) if marks else 0
                if start==len(b.leaves)-1 and b.notes[-1][1]==who: start=0
                for p in b.leaves[start:start+3]:
                    if b.retired is None: s.read(who,b,p)
                if access and b.retired is None:
                    b.notes.append((year,who,b.leaves[min(start+2,len(b.leaves)-1)]))
        if on_year is not None: on_year(s,yearly[year])
    return s
