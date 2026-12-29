"""Fit short word paths, then decode through two-word joins from an observed scene."""
from collections import defaultdict, Counter
from pathlib import Path
import json, re, sys, gzip, math

def tokens(line):
    return re.findall("[a-z]+(?:'[a-z]+)*",line.lower().replace('’',"'"))


def five(words):
    return zip(words,words[1:],words[2:],words[3:],words[4:])


def fit(root):
    edges=Counter()
    corpus=set()
    for book in ['shakespeare','blake']:
        text=(root/(book+'.txt')).read_text()
        corpus.update(five(tokens(text)))
        for line in text.splitlines():
            line=line.strip()
            w=tokens(line)
            if not 6<=len(w)<=12 or line[-1] not in '.?!;,:': continue
            if any(s in line for s in ('[','_',']')): continue
            edges['start',*w[:4]]+=1
            edges['end',*w[-4:]]+=1
            for i in range(1,len(w)-4):
                edges['mid',*w[i:i+4]]+=1
    return edges,corpus


def paths(edges,forbidden,keywords):
    starts,ends,mid=defaultdict(list),defaultdict(list),defaultdict(list)
    for (kind,a,b,c,d),n in edges.items():
        if kind=='start': starts[c,d].append(((a,b),n))
        elif kind=='end': ends[a,b].append(((c,d),n))
        else: mid[a,b].append(((c,d),n))
    for pivot,beginnings in starts.items():
        for head,n in beginnings:
            prefix=head+pivot
            if len(set(prefix))<4: continue
            for join,freq in [((),1)]+mid.get(pivot,[]):
                body=prefix+join
                if join and keywords.isdisjoint(body): continue
                for tail,m in ends.get(join or pivot,[]):
                    w=body+tail
                    if keywords.isdisjoint(w) or len(set(w))<len(w)-1: continue
                    if not forbidden.isdisjoint(five(w)): continue
                    yield w,n*m*freq


MOTIF={
    'write':'letter hand ink paper write words seal pen',
    'wait':'sleep night silence silent wait alone still absent',
    'confess':'kiss secret lips speak heart tongue confess',
    'vow':'love true vow oath promise wedding bride ring faith',
    'burn':'fire flame ash ashes burn dust smoke coal',
    'mend':'again home return pity pardon forgive tears mercy',
    'war':'army sword war field blood soldier arms drum death grave',
    'peace':'peace spring garden bed rose summer morning light',
}


def render(play,edges,forbidden):
    # Use the selected turn and both participants' actions to assign motifs.
    cues=[]
    for arm in play['arms']:
        history=arm['history']
        turn=next(r for r in history if r['day']==arm['turn'])
        topics=['war' if turn['war'] else 'peace',turn['action'],turn['partner_action']]
        topics.extend(x[k] for x in history for k in ('action','partner_action'))
        cues.append(list(dict.fromkeys(topics)))
    lex={k:set(MOTIF[k].split()) for topics in cues for k in topics}
    index=defaultdict(list)
    for topic,words in lex.items():
        for word in words: index[word].append(topic)
    pools=defaultdict(dict)
    for line,freq in paths(edges,forbidden,set(index)):
        if line[-1] in 'a an be at in by if on of so as the and for from to or his thy my with'.split(): continue
        start=line[0] in 'i my thou thy you we come give take let but love o she he and now when why what'.split()
        score=3*start+2*(len(line)==6)+math.log(freq)
        text=' '.join('I' if t=='i' else t for t in line)
        text=text[0].upper()+text[1:]
        for t in line:
            for key in index.get(t,()):
                pools[key][text]=score+2*(line[-1] in lex[key])
    return cues,{key:sorted(v,key=lambda t:(-v[t],t)) for key,v in pools.items()}


if __name__=='__main__':
    out=Path(sys.argv[1])
    play=json.loads((out/'play.json').read_text())
    edges,corpus=fit(Path(__file__).resolve().parents[2]/'corpus')
    with gzip.open(out/'poet.tsv.gz','wt') as f:
        for k,n in edges.items(): print(*k,n,file=f,sep='\t')
    cues,pools=render(play,edges,corpus)
    print(len(edges),cues,{k:len(v) for k,v in pools.items()})
    with (out/'lines.tsv').open('w') as f:
        for key,lines in pools.items():
            for j,line in enumerate(lines): print(key,j,line,file=f,sep='\t')
    (out/'cues.json').write_text(json.dumps(cues))
