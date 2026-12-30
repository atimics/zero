"""A small domestic simulation. Actions update persistent object state."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'unsaid'))
from speak import *
from dataclasses import dataclass,asdict

@dataclass(frozen=True)
class Act:
    verb:str
    item:str
    result:str
    motive:str
    prep:str=''
    place:str=''
    owner:str='the'
    subject:str='i'


class House:
    def __init__(self):
        self.state=dict(cup='shelf',lamp='cold',cloak='torn',door='shut')
        self.used=Counter()
        self.last=''
        self.room='kitchen'

    def observe(self,k):
        if k=='exile':
            self.room='lodging'
            self.state.update(door='shut',lamp='cold')
        if k=='letter':
            self.state.update(letter='sealed',answer='blank')

    def options(self):
        s=self.state
        if s['cup']=='shelf':
            yield Act('set','cup','table','invite','on','table','your')
        else:
            yield Act('washed','cup','shelf','avoid','at','basin','your')
            yield Act('stood','cup','table','wait','on','table','your','item')
        if s['lamp']=='cold':
            yield Act('lit','lamp','lit','invite','in','window')
        else:
            yield Act('extinguished','lamp','cold','avoid')
            yield Act('burned','lamp','cold','wait','until','dawn','the','item')
        if s['door']=='shut':
            yield Act('opened','door','open','invite')
        else: yield Act('closed','door','shut','avoid')
        if s['cloak']=='torn':
            yield Act('mended','cloak','whole','repair','by','window','your')
        else:
            yield Act('wore','cloak','whole','keep','in','rain','your')
        if 'letter' not in s: return
        if s['letter']=='sealed':
            yield Act('broke','seal','open','seek',owner='your')
        elif s['letter']=='hidden':
            yield Act('took','letter','open','seek','from','drawer','your')
        else:
            yield Act('hid','letter','hidden','avoid','in','drawer','your')
            yield Act('read','letter','open','keep','by','window','your')
        if s['answer']=='blank':
            yield Act('began','answer','draft','repair',owner='my')
        elif s['answer']=='draft':
            yield Act('burned','answer','blank','avoid',owner='my')
            yield Act('finished','answer','ready','repair',owner='my')
            yield Act('lay','answer','draft','wait','on','table','my','item')
        else:
            if s['answer']=='ready': yield Act('folded','answer','folded','keep',owner='my')
            else: yield Act('unfolded','answer','ready','seek',owner='my')

    def apply(self,a):
        key='letter' if a.item=='seal' else a.item
        self.state[key]=a.result
        self.last=a.verb
        self.used[a.item]+=1


def features(d,house,a):
    values=[1.,d['trust'],d['longing'],d['resentment'],d['guilt'],d['grief']]
    return [v*int(a.motive==mot) for mot in ('invite','avoid','keep','seek','repair','wait')
            for v in values]+[float(a.verb==house.last),min(2,house.used[a.item]),float(a.item=='seal')]


def simulate(d,h,opts,rng):
    # Synthetic supervision only. No text, timeline ID or names.
    drives=dict(invite=3*d['trust']+d['longing']-3*d['grief'],
                avoid=4*d['resentment']+d['guilt']-d['trust'],
                keep=2*d['longing']+2*d['grief'],seek=d['longing']+d['resentment'],
                repair=4*d['guilt']+d['trust'],wait=3*d['grief']+d['longing'])
    weights=[math.exp(1.45*(drives[a.motive]-2*(h.last==a.verb)
                 -.35*min(2,h.used[a.item])+1.4*(a.item=='seal'))) for a in opts]
    return rng.choices(range(len(opts)),weights=weights)[0]
