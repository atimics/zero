"""Fit syntax, prosody, imagery and a sparse semantic discriminator."""
import sys,json,math,gzip,random,re
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'composition'))
import syntax
from lyric import tagger


def verse(path,m):
    uni,bi,tri,length=Counter(),Counter(),Counter(),Counter()
    context=defaultdict(Counter)
    images=[]
    tag=tagger(m)
    for row in map(json.loads,path.open()):
        if row['split']!='train': continue
        w=row['tokens']
        full=['^',*w,'$']
        uni.update(full)
        bi.update(' '.join(z) for z in zip(full,full[1:]))
        tri.update(' '.join(z) for z in zip(full,full[1:],full[2:]))
        length[row['syllables']]+=1
        for a in set(w): context[a].update(set(w)-{a})
        if 'like' not in w: continue
        i=w.index('like')
        t=tag(w)
        if t[i]!='IN' or not i: continue
        for j in range(i+1,min(i+4,len(w))):
            if t[j] not in ('DT','JJ','NN','NNS','PRP$','VBG','VBN'): break
            if t[j] in ('NN','NNS'):
                if j>i+1 and t[i+1] in ('DT','PRP$') and not set(w[i:j+1])&{'no','not','never'}:
                    images.append([w[i:j+1],row['source'],row['line'],w[:i]])
                break
    # Sparse positive pointwise mutual information, excluding very rare contexts.
    z=sum(uni.values())
    vectors={}
    for w,row in context.items():
        if uni[w]<3: continue
        vec={k:math.log(n*z/uni[k]/uni[w]) for k,n in row.items()
             if n>=2 and uni[k]>=5 and n*z>uni[k]*uni[w]}
        norm=math.sqrt(sum(x*x for x in vec.values())) or 1
        vectors[w]={k:v/norm for k,v in vec.items()}
    return dict(uni=uni,bi=bi,tri=tri,length=length,images=images,vectors=vectors)


def checks(reference,reading):
    return [int(reference.get(k)!=reading.get(k)) for k in
            ('agent','predicate','patient','recipient','scope','inner_agent','polarity','object','negated','tense')]


def fit_guard(path):
    # Contrast intended facts with one-field errors, without ever fitting on case 400.
    rng=random.Random(400)
    examples=[]
    events=0
    for row in map(json.loads,path.open()):
        if row['case']>=400: continue
        for e in row['events']:
            if e['kind'] not in ('secret','letter','blood','mercy','love','loss','faith','exile'): continue
            events+=1
            ref=dict(agent=e['actor'],patient=e['target'],predicate=e['kind'],tense='past',negated=False)
            distract=dict(agent=e['target'],patient=e['actor'],predicate='other',tense='future',negated=True)
            if e['kind'] in ('letter','secret'):
                ref.update(scope=e['kind'],inner_agent=e.get('writer',e['target']),
                           polarity=e.get('belief',e['truth']),object='promise',recipient=e['target'])
                distract.update(scope='other',inner_agent='other',polarity=not ref['polarity'],
                                object='other',recipient=e['actor'])
            k=rng.choice(list(distract))
            examples.extend([(checks(ref,ref),1),(checks(ref,{**ref,k:distract[k]}),-1)])
    weights=[0.]*10
    bias=0.
    rng.shuffle(examples)
    for x,y in examples:
        score=bias+sum(a*b for a,b in zip(weights,x))
        step=.08*y/(1+math.exp(y*score))
        bias+=step
        for i,v in enumerate(x): weights[i]+=step*v
    return dict(weights=weights,bias=bias,events=events)


if __name__=='__main__':
    ud,lines,events,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    m=syntax.train(ud/'en_ewt-ud-train.conllu')
    poet=verse(lines,m)
    guard=fit_guard(events)
    print(m['n'],len(poet['images']),guard)
    with gzip.open(out/'meaning.gz','wt') as f:
        json.dump(dict(syntax=m,poet=poet,guard=guard),f)
