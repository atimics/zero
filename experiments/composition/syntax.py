"""Induce local dependency productions and a sparse lexical tag model from UD."""
from collections import Counter,defaultdict
import json,math,re,sys,gzip
from pathlib import Path

def examples(path):
    for block in path.read_text().strip().split('\n\n'):
        sid=''
        nodes={}
        for l in block.splitlines():
            if l.startswith('# sent_id = '): sid=l[12:]
            x=l.split('\t')
            if not x[0].isdigit(): continue
            i=int(x[0])
            nodes[i]=(x[1].lower(),x[2].lower(),x[4],int(x[6]),x[7])
        yield sid,nodes


def local(nodes):
    kids=defaultdict(list)
    for j,(_,_,_,parent,r) in nodes.items():
        if r!='punct': kids[parent].append((j,r))
    for i,(w,lemma,pos,parent,role) in nodes.items():
        if role=='punct': continue
        order=tuple(r for j,r in sorted(kids[i]+[(i,'@')]))
        if len(set(order))!=len(order): continue
        yield i,pos,lemma,role,order


def train(path):
    forms=defaultdict(Counter)
    counts=defaultdict(Counter)
    origins={}
    lex=defaultdict(Counter)
    tags=defaultdict(Counter)
    trans=defaultdict(Counter)
    suffix=defaultdict(Counter)
    n=0
    for sid,nodes in examples(path):
        n+=1
        prev='^'
        for w,lemma,pos,head,rel in nodes.values():
            if not re.fullmatch("[a-z']+",w): continue
            tags[w][pos]+=1
            trans[prev][pos]+=1
            prev=pos
            suffix[w[-3:]][pos]+=1
            forms[lemma,pos][w]+=1
        trans[prev]['$']+=1
        for i,pos,lemma,role,order in local(nodes):
            for lev in (pos,pos+'/'+role,pos+'/'+role+'/'+lemma):
                key=lev+'|'+' '.join(sorted(order))
                counts[key][' '.join(order)]+=1
                origins.setdefault(key+'|'+' '.join(order),[sid,i])
    return dict(n=n,forms={'/'.join(k):v.most_common(1)[0][0] for k,v in forms.items()},
                rules=counts,source=origins,tags=tags,trans=trans,suffix=suffix)


def rule(m,pos,role,lemma,children):
    bag=' '.join(sorted(['@',*children]))
    for lev in [pos+'/'+role+'/'+lemma,pos+'/'+role,pos]:
        key=lev+'|'+bag
        if key not in m['rules']: continue
        order=max(m['rules'][key],key=m['rules'][key].get)
        return order.split(),m['source'][key+'|'+order]
    raise ValueError((pos,role,bag))


def linearize(m,tree,role='root',*,surface=False):
    pos,lemma,children=tree
    order,origin=rule(m,pos,role,lemma,children)
    head=m['forms'].get(lemma+'/'+pos,lemma) if not surface and pos.startswith('VB') else lemma
    trace=[dict(pos=pos,head=head,order=order,source=origin)]
    result=[]
    for r in order:
        if r=='@': result.append(head)
        else:
            words,steps=linearize(m,children[r],r)
            result.extend(words)
            trace.extend(steps)
    return result,trace


def evaluate(m,path):
    score=Counter()
    for sid,nodes in examples(path):
        for i,pos,lemma,role,order in local(nodes):
            if len(order)<2: continue
            score['nonleaf']+=1
            try: pred,_=rule(m,pos,role,lemma,[r for r in order if r!='@'])
            except ValueError: continue
            score['covered']+=1
            score['ordered']+=tuple(pred)==order
            score['head_first']+=order[0]=='@'
            score['random_expected']+=1/math.factorial(len(order))
    return score


if __name__=='__main__':
    data,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    m=train(data/'en_ewt-ud-train.conllu')
    with gzip.open(out/'syntax.gz','wt') as f: json.dump(m,f)
    result=evaluate(m,data/'en_ewt-ud-test.conllu')
    print(m['n'],len(m['rules']),result)
    (out/'syntax-test.json').write_text(json.dumps(result,indent=2)+'\n')
