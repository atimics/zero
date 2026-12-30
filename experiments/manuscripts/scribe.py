"""ZERO literary checkpoint with personal word-transition learning."""
import sys, gzip, hashlib, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'books'))
from shelf import *
sys.path.insert(0,str(ROOT/'thousand'))
import houses

def split(text):
    return re.findall("[a-z]+(?:'[a-z]+)*",text.lower().replace('’',"'"))

class Poet:
    def __init__(self,m):
        self.symbols=m['symbols']
        self.uni=m['poet']['uni']
        self.tags=m['syntax']['tags']
        self.next=[defaultdict(Counter) for _ in range(2)]
        for key,n in m['poet']['tri'].items():
            a,b,c=key.split()
            self.next[0][a,b][c]=n
            self.next[1][c,b][a]=n
        for key,n in m['poet']['bi'].items():
            a,b=key.split()
            self.next[0][a,][b]=n
            self.next[1][b,][a]=n
        self.banned=set()
        for name in ('shakespeare','blake','crowley'):
            w=split((ROOT.parent/'corpus'/(name+'.txt')).read_text())
            self.banned.update(zip(w,w[1:],w[2:],w[3:],w[4:]))
        self.learned=Counter()

    @lru_cache(None)
    def candidates(self,d,key):
        hist=self.next[d].get(key,{})
        total=sum(hist.values())
        return [(w,math.log(n/(total+3))) for w,n in
                sorted(hist.items(),key=lambda p:-p[1])[:10]]

    def line(self,focus,reader,used,seed):
        rng=random.Random(seed)
        # Expand in both directions around an experienced concept.
        def extend(initial,d):
            beam=[(0.,initial)]
            ends=[]
            stop='^' if d else '$'
            for step in range(8):
                grow=[]
                for score,seq in beam:
                    seen=set()
                    for size in (2,1):
                        if size>len(seq): continue
                        for w,logp in self.candidates(d,seq[-size:]):
                            if w in seen: continue
                            seen.add(w)
                            value=score+logp-(1.4 if size==1 and len(seq)>1 else 0)
                            if w==stop:
                                ends.append((value,seq))
                                continue
                            if w in seq or w in ('^','$'): continue
                            pair=(w,seq[-1]) if d else (seq[-1],w)
                            new=seq+(w,)
                            five=new[-5:][::-1] if d else new[-5:]
                            if five in self.banned: continue
                            value+=.48*math.log1p(reader.pairs[pair])+.18*math.log1p(reader.words[w])
                            value+=.15*math.log1p(self.learned[' '.join(pair)])-.8*used[w]+rng.random()*.8
                            grow.append((value,new))
                beam=sorted(grow,reverse=True)[:7]
            return ends
        starts=extend((focus,),1)
        starts=sorted(starts,key=lambda z:z[0]/len(z[1]),reverse=True)[:5]
        pool=[]
        for score,rev in starts or [(0.,(focus,))]:
            for total,line in extend(rev[::-1],0):
                if len(line)<4: continue
                merit=(score+total)/len(line)-.18*abs(len(line)-8)
                pool.append((merit,line))
        line=max(pool)[1] if pool else (focus,)
        used.update(line)
        text=' '.join('I' if w=='i' else w for w in line)
        return text[0].upper()+text[1:]+'.'

    def anchor(self,topic,reader,used,seed):
        opt=Counter(self.symbols.get(topic,{}))
        opt[topic]=1.1
        rng=random.Random(seed)
        return max(opt,key=lambda w:opt[w]+.32*math.log1p(reader.words[w])+
                   .2*math.log1p(self.learned[w])-1.6*used[w]+rng.random()*.6)

def manuscript(s,who):
    reader=s.people[who]
    options=[]
    for t,uid,p in reader.read:
        b=s.books[uid]
        if b.retired is None and b.holder==who and p in b.leaves and b.author!=who:
            options.append((bool(b.author),b.made,t,p,uid))
    if options:
        *_,p,uid=max(options)
        return s.books[uid],p

def season(poet,seed,output):
    memories=defaultdict(list)
    def write(s,events):
        for e in events:
            for who in {e['actor'],e['target']}:
                if e['kind'] in poet.symbols:
                    memories[who].append(e['kind'])
        if s.t not in (20,45,70,95): return
        for who in sorted(s.active.values()):
            reader=s.people[who]
            used=Counter()
            key=f'{seed}/{s.t}/{who}'
            source=manuscript(s,who)
            note=None
            if source:
                b,p=source
                nouns=[w for w in split(b.text(p)) if len(w)>3 and
                       'NN' in poet.tags.get(w,{}) and (w,) in poet.next[0]]
                anchor=max(nouns,key=lambda w:reader.words[w]/math.sqrt(poet.uni.get(w,1))) if nouns else b.kind
                line=poet.line(anchor,reader,used,key)
                s.annotate(who,b,p,line)
                note=dict(uid=b.uid,author=b.author,title=b.title,page=p,text=line)
            memory=memories[who] or ['legacy']
            lines=[]
            for j in range(4):
                topic=memory[round(j*(len(memory)-1)/3)]
                focus=poet.anchor(topic,reader,used,key+str(j))
                lines.append(poet.line(focus,reader,used,key+str(j)))
            book=s.publish(who,lines)
            output.append(dict(year=s.t,author=who,uid=book.uid,note=note,lines=lines))
    return write

def history(poet,events,case):
    # A fifth cohort receives the estates after the recorded century.
    families=sorted({e['actor'].split()[-1] for e in events if e['kind']=='legacy'})
    heirs=[dict(year=101,kind='legacy',actor='Heir '+h,target='Heir '+h) for h in families]
    manuscripts=[]
    s=replay(events+heirs,case,101,on_year=season(poet,case,manuscripts))
    return s,manuscripts
