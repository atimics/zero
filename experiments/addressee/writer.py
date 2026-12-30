"""Audience-aware sparse language adaptation over ZERO's literary checkpoint."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'manuscripts'))
from scribe import *

# Semantic cue sets, no lines, sentence patterns or line positions.
AUDIENCE={'future':'child unborn infant birth cradle mother babe tomorrow',
          'dead':'dead grave death dust ghost bones memory silence'}
PURPOSE={'shelter':'safety shelter light sleep peace tender gentle heart',
         'warn':'danger blood sword winter fire night fear grief',
         'pardon':'forgive mercy fault pity pardon shame wrong tears',
         'remember':'remember voice name hand letter promise love truth'}
CUES={k:tuple(v.split()) for k,v in {**AUDIENCE,**PURPOSE}.items()}
HIDDEN={'warn':'war','shelter':'death','pardon':'guilt','remember':'forget'}
ADDRESS=set('thee thy thou thine you your'.split())

class Listener:
    def __init__(self):
        self.counts={k:Counter() for k in CUES}
        self.totals=Counter()

    def study(self,labels,seq):
        # Learn context beyond the explicit audience and motive labels.
        for k in labels:
            self.counts[k].update(seq)
            self.totals[k]+=len(seq)

    def prepare(self):
        self.weights={}
        for group in [AUDIENCE,PURPOSE]:
            counts=sum((self.counts[k] for k in group),Counter())
            for k in group:
                share=(self.totals[k]+1)/(sum(counts.values())+len(group))
                self.weights[k]={w:math.log((self.counts[k][w]+2*share)/((n+2)*share))
                                 for w,n in counts.items() if n>=3}

    def score(self,k,line):
        return sum(self.weights[k].get(w,0) for w in line)/math.sqrt(len(line))

def private(s,who,events):
    mine=[e for e in events if who in (e['actor'],e['target'])]
    legacy=next((e for e in mine if e['kind']=='legacy'),{})
    return dict(dispute=legacy.get('dispute',0),estate=legacy.get('estate',6),
                events=[e['kind'] for e in mine])

def page_words(s,who,author):
    words=Counter()
    for _,uid,p in s.people[who].read:
        b=s.books[uid]
        if b.author==author and author: words.update(split(b.lines[p]))
    return words

class Author(Poet):
    def __init__(self,m):
        super().__init__(m)
        self.listener=Listener()
        # Weak supervision on the base literary vocabulary. Personal exposure
        # enters separately and only via dated reading records.
        for key,n in m['poet']['tri'].items():
            seq=key.split()
            for k,terms in CUES.items():
                if any(w in terms for w in seq):
                    self.listener.study([k],seq*min(n,10))
        self.listener.prepare()

    def expand(self,focus,reader,used,rng,avoid):
        # Decode outward from a salient word. End markers and token transitions
        # are learned. Never retrieve a complete source line.
        def direction(start,d,width,steps):
            beam=[(0.,start)]
            ends=[]
            stop='^' if d else '$'
            for _ in range(steps):
                grow=[]
                for score,seq in beam:
                    seen=set()
                    for size in (2,1):
                        if len(seq)<size: continue
                        for w,lp in self.candidates(d,seq[-size:]):
                            if w in seen: continue
                            seen.add(w)
                            value=score+lp-1.25*(size==1 and len(seq)>1)
                            if w==stop:
                                ends.append((value,seq))
                                continue
                            if w in seq or w in ('^','$'): continue
                            pair=(w,seq[-1]) if d else (seq[-1],w)
                            new=seq+(w,)
                            if (new[-5:][::-1] if d else new[-5:]) in self.banned: continue
                            if pair in avoid: continue
                            value+=.36*math.log1p(reader.pairs[pair])+.13*math.log1p(reader.words[w])
                            value+=.09*math.log1p(self.learned[' '.join(pair)])-.55*used[w]+rng.random()*.8
                            grow.append((value,new))
                beam=sorted(grow,reverse=True)[:width]
            return ends
        starts=sorted(direction((focus,),1,6,8),key=lambda x:x[0]/len(x[1]),reverse=True)
        output=[]
        for left,rev in starts[:4] or [(0.,(focus,))]:
            for right,line in direction(rev[::-1],0,6,9):
                if 5<=len(line)<=12:
                    score=(left+right)/len(line)-.14*abs(len(line)-8)+.25*bool(ADDRESS.intersection(line))
                    output.append((score,line))
        return output or [(-10.,(focus,))]

    def compose(self,s,who,events,case,role,recipient):
        personal=private(s,who,events)
        reader=s.people[who]
        source=page_words(s,who,recipient)
        risk=personal['dispute']>0 or personal['estate']<6
        motive=('warn' if risk else 'shelter') if role=='future' else ('pardon' if risk else 'remember')
        hidden=HIDDEN[motive]
        rng=random.Random(f'{case}:{who}:{s.t}')
        # Construct a pool of possible subjects. No fixed sequence of topics.
        focus=Counter()
        for event in personal['events']:
            if event in self.symbols:
                focus[event]+=1.1
                for w,n in self.symbols[event].items(): focus[w]+=.55*n
        for w in CUES[role]: focus[w]+=1.45
        for w in CUES[motive]: focus[w]+=1.3
        for w in source:
            if 'NN' in self.tags.get(w,{}) and len(w)>3: focus[w]+=1.3
        for w in list(focus):
            if (w,) not in self.next[0] or (w,) not in self.next[1]: del focus[w]
            else: focus[w]+=.22*math.log1p(reader.words[w])+.12*math.log1p(self.learned[w])+rng.random()*.7
        agenda=[]
        while len(agenda)<6:
            def priority(w):
                groups=[CUES[role],CUES[motive],personal['events'],source]
                return focus[w]+sum(.95 for group in groups if w in group and not any(v in group for v in agenda))
            w=max(focus,key=priority)
            agenda.append(w)
            del focus[w]
        used=Counter()
        avoid=set()
        pools=[]
        draft=[]
        for w in agenda:
            pool=self.expand(w,reader,used,rng,avoid)
            line=max(pool)[1]
            draft.append(line)
            used.update(line)
            avoid.update(zip(line,line[1:]))
            pools.append(pool)
        # One revision pass. The projected response is a learned lexical
        # score, never a message or observation from the absent person.
        final=[]
        echoes=set()
        for a,pool in zip(draft,pools):
            def critique(candidate):
                fluency,line=candidate
                audience=self.listener.score(role,line)
                intent=self.listener.score(motive,line)
                familiar=sum(math.log1p(source[w]) for w in line if len(w)>3)
                return (fluency+.47*audience+.35*intent+.12*familiar
                        -.7*sum(pair in echoes for pair in zip(line,line[1:]))
                        -1.6*(hidden in line)+.06*(line==a))
            revised=max(pool,key=critique)[1]
            final.append(revised)
            echoes.update(zip(revised,revised[1:]))
        previous=final
        if hasattr(self,"revise"):
            final=self.revise(pools,previous,personal,role,motive,hidden)
        def render(seq):
            value=' '.join('I' if k=='i' else k for k in seq)
            return value[0].upper()+value[1:]+'.'
        return dict(author=who,year=s.t,role=role,recipient=recipient,motive=motive,
                    hidden=hidden,agenda=agenda,private=personal,echoes=dict(source),
                    **({"previous":list(map(render,previous))} if hasattr(self,"revise") else {}),
                    draft=list(map(render,draft)),final=list(map(render,final)))

def century(poet,events,case,swap=False):
    observed=[]
    works=[]
    def write(s,today):
        observed.extend(today)
        if s.t not in (20,45,70,95): return
        for who in sorted(s.active.values()):
            house=who.split()[-1]
            previous=[e['actor'] for e in observed if e['kind']=='loss' and
                      e['actor'].split()[-1]==house and e['year']<s.people[who].entered]
            dead=previous[-1] if previous else None
            role='dead' if dead else 'future'
            if who in ('Mera Rillbank','Corin Gannet') and case==400 and s.t==95:
                role='future' if who.startswith('Mera') else 'dead'
                if swap: role='dead' if role=='future' else 'future'
                dead='Willem Gannet'
            recipient=dead if role=='dead' else 'unborn child'
            w=poet.compose(s,who,observed,case,role,recipient)
            w['uid']=s.publish(who,w['final']).uid
            works.append(w)
    s=replay(events,case,95,on_year=write)
    return works,s
