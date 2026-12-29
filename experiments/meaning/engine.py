"""Constrained first-person decoding. No literal clauses or order templates."""
from train import checks, syntax, json, gzip, Path, math, sys
from perform import concepts,CUES
from lyric import blocklist,five
from verse import syllables
from itertools import product
import re

VOICE='Rose'
HEARER='Willem'
# Single-word realizations. Syntax and inflection come from the fitted tables.
WORDS={'believe':['think','believe'],'learn':['learn','discover'],
       'follow':['follow','serve'],'promise':['promise','oath','word','vow'],
       'punished':['punished'],'forgave':['forgave'],'fled':['fled']}


def pron(name,rel):
    if name==VOICE: return 'I' if rel=='nsubj' else 'me'
    if name==HEARER: return 'you'
    return name


def nominals(x,rel,owner):
    if x in (VOICE,HEARER): return [('PRP',pron(x,rel),{})]
    if x=='promise':
        return [('NN',n,{'nmod:poss':('PRP$','my' if owner==VOICE else 'your',{})})
                for n in WORDS[x]]
    return [('NN',x,{'det':('DT','a' if x=='letter' else 'the',{})})]


def expand(f):
    children={}
    for key,rel in [('patient','obj'),('recipient','iobj'),('agent','nsubj')]:
        if key in f: children[rel]=nominals(f[key],rel,f['agent'])
    if 'content' in f: children['ccomp']=list(expand(f['content']))
    anterior=f.get('anterior',False)
    for items in product(*children.values()):
        base=dict(zip(children,items))
        if anterior: base['aux']=('VBD','have',{})
        for marked in ([True,False] if anterior else [False]):
            edges=base.copy()
            if marked: edges['mark']=('IN','that',{})
            for w in WORDS.get(f['predicate'],[f['predicate']]):
                yield ('VBN' if anterior else 'VBD',w,edges)


def features(f):
    d={k:v for k,v in f.items() if k!='content'}
    d.update(tense='past',negated=False)
    if 'content' in f:
        c=f['content']
        d.update(scope=f['predicate'],inner_agent=c['agent'],polarity=c['predicate']=='keep',object=c['patient'])
    return d


def corrupt(f):
    # Explicit competing meanings, never a different order supplied by the caller.
    swap={VOICE:HEARER,HEARER:VOICE}
    for k in ('agent','patient','recipient'):
        if f.get(k) in swap: yield {**f,k:swap[f[k]]}
    if f.get('patient') in swap:
        yield {**f,'agent':f['patient'],'patient':f['agent']}
    if 'content' in f:
        c=f['content']
        yield {**f,'predicate':'learn' if f['predicate']=='believe' else 'believe'}
        yield {**f,'content':{**c,'predicate':'break' if c['predicate']=='keep' else 'keep'}}
        yield {**f,'content':{**c,'agent':swap[c['agent']]}}


def guard(m,expected,reading):
    x=checks(features(expected),features(reading))
    return m['bias']+sum(w*v for w,v in zip(m['weights'],x))


def lexical(m,words):
    w=['^']+[t.lower() for t in words]+['$']
    score=0
    for i in range(1,len(w)):
        a,b=w[i-1:i+1]
        p=(m['bi'].get(a+' '+b,0)+.1)/(m['uni'].get(a,0)+20)
        if i>=2:
            p=(m['tri'].get(' '.join(w[i-2:i+1]),0)+10*p)/(m['bi'].get(' '.join(w[i-2:i]),0)+10)
        score+=math.log(p)
    return score/len(w)


def affinity(m,topic,img):
    def sim(a,b):
        if a==b: return 1.
        x=m['vectors'].get(a,{})
        y=m['vectors'].get(b,{})
        return sum(v*y.get(k,0) for k,v in x.items())
    return max((sim(t,img[-1]) for t in topic),default=0)


def project(m,f):
    for tree in expand(f):
        words,trace=syntax.linearize(m['syntax'],tree)
        yield words,trace


def lattice(m,f):
    index={}
    for sense in [f,*corrupt(f)]:
        for words,trace in project(m,sense):
            key=' '.join(words).lower()
            if key in index and index[key][0]!=sense: raise ValueError('ambiguous realization')
            index[key]=sense,trace
    return index


def readback(m,f,line,index):
    if not line.endswith('.'): return None
    parts=line[:-1].lower().split(', ')
    if len(parts)>2: return None
    if len(parts)==2 and parts[1] not in m['allowed']: return None
    item=index.get(parts[0])
    if not item: return None
    sense,trace=item
    if guard(m['guard'],f,sense)<=0 or sense!=f: return None
    return trace


def decode(m,f,kind,state):
    poet=m['poet']
    index=lattice(m,f)
    best=None
    rejected=0
    for surface,(sense,trace) in index.items():
        if guard(m['guard'],f,sense)<=0:
            rejected+=1
            continue
        base=surface.split()
        for img in [[]]+m['images'][kind]:
            if img and (state['last_image'] or img[-1] in state['used'] or img[-1] in base): continue
            w=base+img
            if not m['banned'].isdisjoint(five(state['tail']+w)): continue
            n=sum(syllables(t) for t in w)
            score=lexical(poet,w)*.32-.37*abs(n-9)+.13*math.log(1+poet['length'].get(str(n),0))
            if img: score+=m['quality'][kind][tuple(img)]-.48
            pretty=' '.join('I' if t=='i' else t.capitalize() if t in ('hearth','river') else t for t in base)
            text=pretty[0].upper()+pretty[1:]+(', '+' '.join(img) if img else '')+'.'
            if best is None or score>best[0]: best=(score,text,img,w)
    if best is None: return dict(text='[abstained]',fact=f)
    score,text,img,w=best
    trace=readback(m,f,text,index)
    assert trace
    state['tail']=(state['tail']+w)[-4:]
    state['last_image']=bool(img)
    if img: state['used'].add(img[-1])
    return dict(text=text,fact=f,trace=trace,image_source=m['allowed'].get(' '.join(img)),rejected=rejected)


def prepare(out):
    m=json.load(gzip.open(out/'meaning.gz'))
    m.update(banned=blocklist(),images={},quality={},allowed={})
    for k,terms in CUES.items():
        scores={}
        for img,book,line,_ in m['poet']['images']:
            if not set(img).isdisjoint({'my','thy','your','our','his','her','their','this','that'}): continue
            m['allowed'][' '.join(img)]=[book,line]
            scores[tuple(img)]=3*affinity(m['poet'],terms.split(),img)
        m['quality'][k]=scores
        m['images'][k]=[list(t) for t in sorted(scores,key=scores.get,reverse=True)[:20]]
    return m


def run(m,row,branch):
    state=dict(tail=[],last_image=False,used=set())
    return [dict(event=e,lines=[decode(m,f,e['kind'],state) for f in concepts(e)])
            for e in row[branch] if {e['actor'],e['target']}=={'Rose Rillbank','Willem Gannet'}]


if __name__=='__main__':
    out=Path(sys.argv[1])
    m=prepare(out)
    row=json.loads((Path(__file__).resolve().parents[1]/'composition/case.jsonl').read_text())
    results={b:run(m,row,b) for b in ('events','early_discovery')}
    (out/'performance.json').write_text(json.dumps(results,indent=2)+'\n')
    for k,scenes in results.items():
        print(k)
        for scene in scenes:
            for line in scene['lines']: print(scene['event']['year'],line['text'])
