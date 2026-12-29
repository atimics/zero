"""Induce a tree substitution grammar from literary lines tagged by a sparse HMM."""
from collections import Counter,defaultdict
import gzip,json,math,random,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'century'))
from verse import syllables

def five(w):
    return zip(w,w[1:],w[2:],w[3:],w[4:])


def blocklist():
    forbidden=set()
    for name in ('shakespeare','blake'):
        doc=(Path(__file__).resolve().parents[2]/'corpus'/(name+'.txt')).read_text()
        forbidden.update(five(re.findall("[a-z]+(?:'[a-z]+)*",doc.lower().replace('’',"'"))))
    return forbidden


def tagger(m):
    v=m['tags']
    suffix=m['suffix']
    tr=m['trans']
    denom={k:sum(x.values())+1 for k,x in tr.items()}
    def transition(a,b):
        return math.log((tr.get(a,{}).get(b,0)+.05)/denom.get(a,1))
    def tag(words):
        paths={'^':(0,[])}
        for w in words:
            choices=v.get(w) or suffix.get(w[-3:]) or {'NN':1}
            nexts={}
            for k,n in sorted(choices.items(),key=lambda p:-p[1])[:4]:
                score,t=max((s+transition(p,k),t) for p,(s,t) in paths.items())
                nexts[k]=(score+math.log(n/denom.get(k,1)),t+[k])
            paths=nexts
        return max((s+transition(p,'$'),t) for p,(s,t) in paths.items())[1]
    return tag


def tree(tags,pmi):
    # Data-dependent adjacent merges. Every node spans contiguous tags.
    forest=[(i,i+1,[]) for i in range(len(tags))]
    while len(forest)>1:
        def affinity(k):
            lo,j,_=forest[k]
            hi=forest[k+1][1]
            return pmi.get(tags[j-1]+' '+tags[j],-10)-.34*(hi-lo)
        i=max(range(len(forest)-1),key=affinity)
        forest[i:i+2]=[(forest[i][0],forest[i+1][1],forest[i:i+2])]
    return forest[0]


def nodes(t):
    i,j,children=t
    yield i,j
    for c in children: yield from nodes(c)


def fit(data,syntax):
    tag=tagger(syntax)
    big=Counter()
    uni=Counter()
    pairs=Counter()
    cats=Counter()
    rows=[]
    upper=Counter()
    with data.open() as f:
        for r in map(json.loads,f):
            if r['split']!='train': continue
            w=r['tokens']
            upper.update(t.lower() for t in r['text'].split()[1:] if t.istitle())
            full=['^']+w+['$']
            uni.update(full)
            big.update(a+' '+b for a,b in zip(full,full[1:]))
            if not 6<=len(w)<=12 or r['text'][-1] not in '.?!': continue
            tags=tag(w)
            pairs.update(zip(tags,tags[1:]))
            cats.update(tags)
            rows.append((r['source'],r['line'],w,tags,r['text'][-1]))
    total=sum(cats.values())
    pmi={a+' '+b:math.log(n*total/(cats[a]*cats[b])) for (a,b),n in pairs.items()}
    names={w for w in upper if upper[w]>.3*uni[w]}-{'i','god','heaven'}
    rows=[r for r in rows if not names.intersection(r[2])]
    return dict(rows=rows,big=big,uni=uni,pmi=pmi)


class Grammar:
    def __init__(self,m):
        self.rows=m['rows']
        self.uni=m['uni']
        self.big=m['big']
        self.banned=blocklist()
        self.groups=defaultdict(list)
        self.spans=[]
        self.syl={t:syllables(t) for t in self.uni}
        for ix,(_,_,w,t,_) in enumerate(self.rows):
            parts=list(nodes(tree(t,m['pmi'])))
            self.spans.append(parts)
            for i,j in parts:
                if j-i<=4:
                    self.groups[tuple(t[i:j])].append((ix,i,j))

    def score(self,w):
        # A smoothed, length-normalized lexical likelihood with a meter preference.
        terms=['^',*w,'$']
        z=sum(self.uni.values()) if not hasattr(self,'total') else self.total
        self.total=z
        s=sum(math.log((self.big.get(a+' '+b,0)+8*self.uni.get(b,1)/z)/
                       (8+self.uni.get(a,0))) for a,b in zip(terms,terms[1:]))
        return s/(len(w)+1)

    def generate(self,topic,rng,used,tail):
        pool=[]
        anchors=[]
        for ix,(_,_,w,t,end) in enumerate(self.rows):
            if not topic.isdisjoint(w) and ix not in used: anchors.append(ix)
        rng.shuffle(anchors)
        for ix in anchors[:120]:
            book,line,w,t,end=self.rows[ix]
            # Substitute compatible subtrees from distinct source lines.
            options=[]
            for i,j in self.spans[ix]:
                key=tuple(t[i:j])
                if not 1<=j-i<=4 or len(self.groups[key])<2: continue
                if j-i==1 and self.uni[w[i]]>1000: continue
                for dest,l,r in rng.sample(self.groups[key],min(32,len(self.groups[key]))):
                    if dest==ix: continue
                    _,_,donor,_,_=self.rows[dest]
                    if w[i:j]==donor[l:r]: continue
                    options.append((i,j,dest,l,r))
            if not options: continue
            for _ in range(140):
                parts=[]
                occupied=set()
                for i,j,d,l,r in rng.choices(options,k=5):
                    if d in used or any(x in occupied for x in range(i,j)): continue
                    if any(s[2]==d for s in parts): continue
                    parts.append((i,j,d,l,r))
                    occupied.update(range(i,j))
                    if len(parts)>=2: break
                if len(parts)<2: continue
                out=w[:]
                for i,j,d,l,r in parts: out[i:j]=self.rows[d][2][l:r]
                if topic.isdisjoint(out) or len(set(out))<len(out)-1: continue
                if any(a==b for a,b in zip(out,out[1:])): continue
                if not self.banned.isdisjoint(five(tail+out)): continue
                if sum(a!=b for a,b in zip(w,out))<2: continue
                if sum(1 for x in out if x in topic)<1: continue
                score=self.score(out)-.13*abs(sum(self.syl[k] for k in out)-10)
                score+=.35*len(topic.intersection(out))+.15*int(any(j-i>=2 for i,j,*_ in parts))
                pool.append((score,ix,parts,out))
        if not pool: return dict(text='[abstained]',candidates=0),tail
        score,ix,parts,out=max(pool)
        book,line,w,t,end=self.rows[ix]
        used.update([ix]+[x[2] for x in parts])
        value=' '.join('I' if k=='i' else k for k in out)
        return dict(text=value[0].upper()+value[1:]+end,candidates=len(pool),tags=t,
            source=[book,line],grafts=[dict(span=[i,j],source=self.rows[d][:2],donor_span=[l,r])
                for i,j,d,l,r in parts]),(tail+out)[-4:]


if __name__=='__main__':
    data,out=map(Path,sys.argv[1:])
    m=fit(data,json.load(gzip.open(out/'syntax.gz')))
    print(len(m['rows']),len(m['pmi']))
    with gzip.open(out/'lyric.gz','wt') as f: json.dump(m,f)
