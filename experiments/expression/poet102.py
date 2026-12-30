from diction import *
from collections import defaultdict

class Bard:
    def __init__(self,base,path):
        self.tags,self.bi,self.vec,self.symbols=lexicon(base)
        self.anchors=json.loads((path/'anchors.json').read_text())
        self.gov=acquire(json.loads((base/'inner-books.json').read_text()),self.tags)
        rows=json.load(gzip.open(path/'phrases.gz'))
        self.patterns,self.images=extract(rows,self.tags)
        self.layouts=arrangements()
        self.short=set()
        self.deny=set()
        for name in ('shakespeare','crowley','blake'):
            doc=(ROOT.parent/'corpus'/(name+'.txt')).read_text()
            self.short.update(tuple(split(l)) for l in doc.splitlines() if len(l)<75)
            w=split(doc)
            self.deny.update(zip(w,w[1:],w[2:],w[3:],w[4:]))
        self.learned=defaultdict(Counter)
        self.reader=None
        self.training=False
        self.index=defaultdict(list)
        for i,(w,*_) in enumerate(self.images):
            for token in w:
                if len(token)>3: self.index[token].append(i)
        self.associations={}
        for k,weights in self.anchors.items():
            context=Counter()
            for w,weight in weights.items():
                for dim,value in self.vec.get(w,{}).items():
                    context[dim]+=weight*value
            affinity={x:sum(v*context[t] for t,v in self.vec.get(x,{}).items()) for x in self.index}
            for x,v in self.symbols.get(k,{}).items(): affinity[x]=affinity.get(x,0)+v*.35
            for x,v in weights.items(): affinity[x]=affinity.get(x,0)+v
            self.associations[k]=Counter(affinity)

    def study(self,books):
        for b in books:
            for e,line in zip(b['plan'],b['final']):
                self.learned[e['kind']].update(w for w in split(line) if w in self.index)

    @lru_cache(None)
    def salient(self,k):
        return [i for x,_ in self.associations[k].most_common(18) for i in self.index.get(x,())]

    def phrase(self,e,b,rng):
        k=e['kind']
        subject='i' if e['actor']==b['author'] else e['actor'].split()[0]
        obj=('me' if e['target']==b['author'] else 'you' if e['target']==b['recipient']
             else e['target'].split()[0])
        w,side,work,no,a,t,v=rng.choice(self.patterns)
        out=list(w)
        verb,prep,_=rng.choice(self.gov[k])
        # A metaphorical reading can retain a literary predicate.
        if e['actor']!=e['target'] and rng.random()<.32 and ('VBD' in self.tags.get(w[v],{}) or
                                 ('year' not in e and 'VB' in self.tags.get(w[v],{}))):
            verb,prep=w[v],''
        out[a]=subject
        out[v]=verb
        if e['actor']==e['target']:
            nouns=[x for x in self.anchors[k] if 'NN' in self.tags.get(x,{}) and x!=k]
            if nouns:
                noun=max(nouns,key=self.anchors[k].get)
                mods=[x for x,vv in self.anchors[k].items() if vv>.6 and x not in (verb,noun) and
                      ('JJ' in self.tags.get(x,{}) or x.endswith('ed'))]
                out[t:t+1]=[rng.choice(mods),noun] if mods else [noun]
            else: del out[t]
        else:
            out[t:t+1]=[prep,obj] if prep else [obj]
        return out,side,[work,no]

    def pool(self,e,b,r,rng,exposure):
        k=e['kind']
        topic=self.associations[k]
        relevant=self.salient(k)
        options={}
        for j in range(26):
            source=(exposure if j%3==1 else relevant if j%3==2 else None)
            site,lengths,pauses,work,no=rng.choice(self.layouts)
            trace=[[work,no]]
            image=[]
            parts=[]
            matches=0
            clause,side,origin=self.phrase(e,b,rng)
            if not clause:continue
            for position in range(len(lengths)):
                if position==site:
                    part=clause
                    trace.append(origin)
                    where=side
                else:
                    ix=rng.choice(source) if source else rng.randrange(len(self.images))
                    part,where,book,num=self.images[ix]
                    trace.append([book,num])
                    image.extend(part)
                    source=None
                parts.append(part)
                matches+=int((where=='start')==(position==0))-.3*abs(len(part)-lengths[position])
            seq=[w.lower() for part in parts for w in part]
            if banned(seq,self.deny) or tuple(seq) in self.short:continue
            if len(set(seq))<len(seq)-1:continue
            text=' '.join(' '.join('I' if x=='i' else x for x in p)+mark for p,mark in zip(parts,pauses))
            line=text[0].upper()+text[1:]
            content=[x for x in image if x in self.index]
            value=.43*matches/len(parts)+rng.random()*.95-.16*abs(meter(seq)-10)
            value+=max((topic[x] for x in content if x not in clause),default=0)*1.15
            value+=sum(.34*math.log1p(r.words[x]) for x in content)
            value+=sum(.11*math.log1p(r.pairs[p]) for p in zip(image,image[1:]))
            value+=sum(.09*math.log1p(self.learned[k][x]) for x in content)
            value-=.55*int(len(set(seq))<len(seq))
            value-=.66*max(0,len(parts)-2)
            options[line]=(value,trace)
        if not options: raise ValueError(k)
        return options

    def compose(self,b,r,case):
        rng=random.Random(f"{case}:{b['year']}:{b['author']}")
        exposure=[i for w in r.words for i in self.index.get(w,())]
        pools=[self.pool(e,b,r,rng,exposure) for e in b['plan']]
        def best(p):return max(p,key=lambda l:p[l][0])
        lines=list(map(best,pools))
        b['draft']=lines.copy()
        b['counter']={}
        foils=list(alternatives(b['plan']))
        if self.training:
            for _,f in foils:
                b['counter'][str(f)]=[best(self.pool(e,b,r,rng,exposure)) if e!=old else line
                                  for e,old,line in zip(f,b['plan'],lines)]
        for i,pool in enumerate(pools):
            others=Counter(w for j,l in enumerate(lines) if i!=j for w in split(l) if w in self.index)
            def utility(l):
                u=pool[l][0]-.9*sum(others[w] for w in split(l))
                if self.reader:
                    for _,f in foils:
                        if b['plan'][i]!=f[i]:
                            m=self.reader.margin([b['plan'][i]],[f[i]],[l],b['author'])
                            u+=.52*max(-1,min(1,m))
                return u
            lines[i]=max(pool,key=utility)
        b['final']=lines
        b['sources']=[p[l][1] for p,l in zip(pools,lines)]

def generate(v,keys):
    for seed in keys:
        for case,events in samples.history99(seed):
            for b in century(v,events,case)['books']:yield dict(seed=seed,**b)

def train(base,path,streams):
    for name,offset in streams:
        v=Bard(base,path)
        v.training=True
        allbooks=[]
        for stage in range(4):
            start=offset+8*stage
            batch=list(generate(v,range(start,start+8)))
            v.study(batch)
            allbooks.extend(batch)
            v.reader=Ranker()
            v.reader.fit(allbooks)
            print(name,stage,len(allbooks),len(v.reader.weights),flush=True)
            (path/f'{name}{stage}.json').write_text(json.dumps(
                dict(weights=v.reader.weights,learned=v.learned),sort_keys=True))
        (path/f'{name}-train.json').write_text(json.dumps(allbooks))

if __name__=='__main__':
    base,samples.weather,path=map(Path,sys.argv[1:4])
    train(base,path,[(n,i) for n,i in [('inner',0),('outer',32)] if len(sys.argv)==4 or n==sys.argv[4]])
