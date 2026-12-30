"""Lexical valency and induced dependency ordering, no stored sentences."""
from twins import *
import gzip,json,math
sys.path.insert(0,str(ROOT/'composition'))
import syntax

# Inflected synonyms and argument type. No ordered productions here.
LEX={
 'love':('loved adored cherished',''), 'marriage':('married wed',''),
 'war':('fought battled',''), 'blood':('wounded struck',''),
 'mercy':('spared forgave',''), 'fire':('burned',''),
 'peace':('reconciled','with'), 'faith':('differed','from'),
 'letter':('wrote','to'), 'exile':('fled wandered','-'),
 'trust':('trusted believed',''), 'doubt':('doubted distrusted',''),
 'secure':('inherited received','land'), 'poor':('inherited received','land'),
 'contested':('inherited received','land'),
 'warn':('warn caution',''), 'shelter':('shelter guard protect',''),
 'remember':('remember recall',''), 'pardon':('beg','for')}
QUAL={'secure':'undisputed','poor':'meagre','contested':'disputed'}

def leaf(tag,word):
    return tag,word,{}

class Voice:
    def __init__(self,path,ranker=None,training=False):
        m=json.load(gzip.open(path/'tomorrow.gz'))
        self.syntax=m['syntax']
        self.bi=m['poet']['bi']
        self.ranker=ranker
        self.training=training
        self.images=[]
        self.adjectives=defaultdict(list)
        def likely(word,tag):
            tags=self.syntax['tags'].get(word,{})
            return tags.get(tag,0)>.55*sum(tags.values())
        for pair,n in self.bi.items():
            a,b=pair.split()
            if likely(a,'JJ') and n>=2 and a not in ('other','such','same'):
                self.adjectives[b].append(a)
        for tri,n in m['poet']['tri'].items():
            a,b,c=tri.split()
            # Figurative comparisons may range over remembered nouns. Keep
            # non-comparative adjuncts abstract to avoid invented locations.
            if ((a=='like' or (a in ('in','without','through','against','beyond') and
                    c in {'fear','love','grief','silence','peace','sorrow','pain','darkness',
                          'light','sleep','dream','hope','heart','faith','anger','mind','shame'}))
                and b in ('a','the','my','your') and likely(c,'NN')
                and c.isalpha() and len(c)>3):
                self.images.append((a,b,c,n))
        self.banned=set()
        for name in ('shakespeare','blake','crowley'):
            w=split((ROOT.parent/'corpus'/(name+'.txt')).read_text())
            self.banned.update(zip(w,w[1:],w[2:],w[3:],w[4:]))

    def pool(self,e,book,reader,images,rng):
        k=e['kind']
        verbs,val=LEX[k]
        def person(name,subject=False):
            if name==book['author']: return leaf('PRP','I' if subject else 'me')
            if name==book['recipient']: return leaf('PRP','you')
            return leaf('NNP',name.split()[0])
        args={'nsubj':person(e['actor'],True)}
        if val=='land':
            args['obj']=('NN','land',{'amod':leaf('JJ',QUAL[k])})
        elif val=='-': pass
        elif not val: args['obj']=person(e['target'])
        else:
            obj=person(e['target'])
            if k=='pardon':
                args['obj']=obj
                obj=leaf('NN','forgiveness')
            obj[2]['case']=leaf('IN',val)
            args['obl']=obj
        pos='VBP' if 'year' not in e else 'VBD'
        candidates={}
        for j in range(24):
            v=rng.choice(verbs.split())
            children=args.copy()
            if j%3 and 'obl' not in children and images and k not in QUAL:
                prep,det,noun,_=rng.choice(images)
                mods={'case':leaf('IN',prep)}
                if det in ('a','the'): mods['det']=leaf('DT',det)
                else: mods['nmod:poss']=leaf('PRP$',det)
                adjectives=self.adjectives[noun]
                if adjectives and j%2:
                    adj=rng.choice(adjectives)
                    if det!='a' and adj.isalpha() and reader.words[adj]: mods['amod']=leaf('JJ',adj)
                children['obl']=('NN',noun,mods)
            if j%5==2:
                # Discourse time and speaker emphasis, optional learned position.
                children['advmod']=leaf('RB',rng.choice(['once','then'] if pos=='VBD' else ['still','now']))
            try: words,trace=syntax.linearize(self.syntax,(pos,v,children),surface=True)
            except ValueError: continue
            seq=[w.lower() for w in words]
            if any(x in self.banned for x in zip(seq,seq[1:],seq[2:],seq[3:],seq[4:])): continue
            line=' '.join(words)
            line=line[0].upper()+line[1:]+'.'
            if line in candidates: continue
            utility=sum(.14*math.log1p(self.bi.get(a+' '+b,0))+
                        .23*math.log1p(reader.pairs[a,b]) for a,b in zip(seq,seq[1:]))
            utility+=sum(.1*math.log1p(reader.words[w]) for w in seq)
            utility=utility/len(seq)**.5-.065*abs(len(seq)-6)-.35*('advmod' in children)+rng.random()*.7
            candidates[line]=(utility,trace)
        if not candidates: raise ValueError((e,args))
        return candidates

    def compose(self,b,reader,case):
        rng=random.Random(f"{case}:{b['year']}:{b['author']}")
        images=[x for x in self.images if reader.words[x[2]]]
        # Salience from the writer's own reading, with a bounded influence.
        images=images+[x for x in images if reader.words[x[2]]>=3]
        pools=[self.pool(e,b,reader,images,rng) for e in b['plan']]
        def best(p): return max(p,key=lambda l:p[l][0])
        b['draft']=list(map(best,pools))
        lines=b['draft'].copy()
        b['counter']={}
        if self.training:
            for key,f in alternatives(b['plan']):
                b['counter'][str(f)]=[best(self.pool(e,b,reader,images,rng)) if e!=old else line
                                     for e,old,line in zip(f,b['plan'],lines)]
        if self.ranker:
            foils=[f for _,f in alternatives(b['plan'])]
            for i,p in enumerate(pools):
                def score(l):
                    trial=lines.copy()
                    trial[i]=l
                    evidence=sum(min(1,self.ranker.margin(b['plan'],f,trial,b['author'])) for f in foils)
                    repeated=sum(len(set(split(l)) & set(split(other))-{'i','the','a','me','my','you'})
                                 for j,other in enumerate(lines) if j!=i)
                    return p[l][0]+.7*evidence-.35*repeated
                lines[i]=max(p,key=score)
        b['final']=lines
        b['syntax']=[p[l][1] for l,p in zip(lines,pools)]


def population(writer,keys):
    for seed in keys:
        for case,events in samples.history99(seed):
            for b in century(writer,events,case)['books']:
                del b['syntax']
                yield dict(seed=seed,**b)

