"""Induce short constituents at verse pauses. No source sentence bank."""
from pathlib import Path
import sys,re,math,random,json,gzip
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'self'))
from twins import *
sys.path.insert(0,str(ROOT/'century'))
from verse import syllables
from functools import lru_cache
syllables=lru_cache(None)(syllables)

SUB={'he','she','i','they','we','thou'}
OBJ={'me','him','them','us','thee'}
ADDRESS={'you','your','thee','thy','thou','thine'}
POSSESS={'his','her','my','their','our','thy','your'}
PERSON=SUB|OBJ|ADDRESS|POSSESS
def meter(seq):
    return sum(map(syllables,seq))

def anchors(books):
    # Token-level supervision only. Never carry over position or a phrase.
    counts=defaultdict(Counter)
    total=Counter()
    for b in books:
        names={x.split()[0].lower() for e in b['plan'] for x in (e['actor'],e['target'])}
        for e,line in zip(b['plan'],b['final']):
            words=sorted(set(split(line))-names-PERSON)
            counts[e['kind']].update(words)
            total.update(words)
    result={}
    for k,c in counts.items():
        result[k]={w:round(n/max(c.values())*math.sqrt(n/total[w]),4)
                   for w,n in c.items() if n>=.15*max(c.values()) and len(w)>3}
        result[k][k]=1.
    return result

def banned(seq,grams):
    return any(g in grams for g in zip(seq,seq[1:],seq[2:],seq[3:],seq[4:]))

def lexicon(base):
    m=json.load(gzip.open(base/'tomorrow.gz'))
    return m['syntax']['tags'],m['poet']['bi'],m['poet']['vectors'],m['symbols']

def fragments(tags):
    rows=[]
    deny=set()
    for name in ('shakespeare','blake','crowley'):
        doc=(ROOT.parent/'corpus'/(name+'.txt')).read_text()
        w=split(doc)
        deny.update(zip(w,w[1:],w[2:],w[3:],w[4:]))
        for j,line in enumerate(doc.splitlines()):
            if '[' in line or line.isupper() or len(line)>110: continue
            parts=re.split(r'[,;:.!?—]+',line.strip())
            for i,part in enumerate(parts):
                seq=tuple(split(part))
                if not 2<=len(seq)<=4 or len(seq)==len(split(line)): continue
                if any(t.istitle() and t!='I' for t in part.strip().split()[1:]): continue
                if any(t not in tags and t not in PERSON for t in seq): continue
                if any(max(tags.get(w,{'?':1}),key=tags.get(w,{'?':1}).get)=='NNP' and w!='i' for w in seq):continue
                rows.append((seq,'start' if not i else 'end',name,j+1))
    return rows,deny

def prepare(base,out):
    out.mkdir(exist_ok=True)
    tags,bi,vectors,symbols=lexicon(base)
    rows,deny=fragments(tags)
    d=anchors(json.loads((base/'inner-books.json').read_text()))
    (out/'anchors.json').write_text(json.dumps(d,sort_keys=True))
    with gzip.GzipFile(out/'phrases.gz','wb',mtime=0) as f:
        f.write(json.dumps(rows).encode())
    print(len(rows),len(deny),flush=True)

if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))

def acquire(books,tags):
    # Lexical case government only, from observed adjacent pairs. A candidate
    # action is the word associated with the actor, ignoring common adverbs.
    gov=defaultdict(Counter)
    for b in books:
        for e,line in zip(b['plan'],b['final']):
            w=split(line)
            actor='i' if e['actor']==b['author'] else e['actor'].split()[0].lower()
            if actor not in w: continue
            p=w.index(actor)+1
            while p<len(w) and 'RB' in tags.get(w[p],{}): p+=1
            if p==len(w): continue
            target=('me' if e['target']==b['author'] else 'you' if e['target']==b['recipient']
                    else e['target'].split()[0].lower())
            prep=next((x for x,y in zip(w[p+1:],w[p+2:]) if y==target and
                       max(tags.get(x,{'?':1}),key=tags.get(x,{'?':1}).get) in ('IN','TO')),'')
            gov[e['kind']][(w[p],prep)]+=1
    return {k:[(w,prep,n) for (w,prep),n in c.most_common() if n>=max(c.values())*.15]
            for k,c in gov.items()}

def extract(rows,tags):
    # Induce verb substitution sites from attested subjects and complements.
    patterns,images=[],[]
    seen=set()
    for words,side,work,no in rows:
        w=tuple(words)
        if w in seen or set(w)&{'not','never','nor',"ne'er","n't"}: continue
        seen.add(w)
        labels=[max(tags.get(x,{'?':1}),key=tags.get(x,{'?':1}).get) for x in w]
        sub=[j for j,x in enumerate(w) if x in SUB]
        obj=[j for j,x in enumerate(w) if x in OBJ|{'you'}]
        if len(sub)==len(obj)==1 and sub[0]<obj[0]:
            a,b=sub[0],obj[0]
            candidates=[j for j in range(a+1,b) if any(k.startswith('VB') for k in tags.get(w[j],{}))]
            if len(candidates)==1:
                v=candidates[0]
                if all(j in (a,b,v) or labels[j] in ('RB','CC','UH') for j in range(len(w))):
                    patterns.append((w,side,work,no,a,b,v))
        if len(w)<3 or set(w)&(SUB|OBJ|{'you','his','their','her','our','thine'}):continue
        if labels[-1] not in ('NN','NNS','JJ','VBN','VBG'): continue
        if labels[0] in ('VB','VBD','VBP','VBZ','CC','MD'):continue
        if not any(t in ('NN','NNS') for t in labels):continue
        if not any(t in ('IN','DT','PRP$','VBP','VBD','VBZ','VBG','JJ') for t in labels):continue
        if any(x.endswith("'s") or x in ('which','who','that','what','where','why','if') for x in w):continue
        images.append((w,side,work,no))
    return patterns,images

def arrangements():
    """Empirical verse-line layouts. Store lengths, pauses and the role site only."""
    layouts=[]
    for name in ('shakespeare','blake','crowley'):
        doc=(ROOT.parent/'corpus'/(name+'.txt')).read_text()
        for i,line in enumerate(doc.splitlines(),1):
            line=line.strip()
            if not line or line.isupper() or '[' in line or len(line)>100:continue
            chunks=re.split(r'([,;:!?—.]+)',line)
            pauses=chunks[1::2]
            groups=[split(s) for s in chunks[::2]]
            if not groups[-1]: groups.pop()
            if not groups or any(not g or len(g)>6 for g in groups):continue
            if len(groups)>3 or sum(map(len,groups))>13:continue
            sites=[j for j,g in enumerate(groups) if set(g)&SUB and set(g)&(OBJ|{'you'})]
            if len(sites)!=1:continue
            terminal=pauses[-1] if len(pauses)==len(groups) else ''
            if terminal not in ('.','!','?'):continue
            if any(p not in (',',';',':','—') for p in pauses[:-1]):continue
            layouts.append([sites[0],list(map(len,groups)),pauses,name,i])
    return layouts
