"""Grow a verse line in both directions from a motif. No supplied line frames."""
import random, re, sys, json
from pathlib import Path
from collections import defaultdict

def words(line):
    return re.findall("[a-z]+(?:'[a-z]+)*",line.lower().replace('’',"'"))


def fit(source):
    edges=[defaultdict(list),defaultdict(list)]
    for line in source.splitlines():
        tokens=words(line)
        if not 6<=len(tokens)<=14 or '[' in line or '_' in line: continue
        for graph,row in zip(edges,(tokens,tokens[::-1])):
            t=['^']+row+['$']
            for i in range(1,len(t)):
                for n in (1,2,3):
                    if i>=n: graph[tuple(t[i-n:i])].append(t[i])
    return edges


def syllables(w):
    return max(1,len(re.findall('[aeiouy]+',w))-int(w.endswith('e') and not w.endswith('le')))


def grow(graph,line,rng):
    while len(line)<13:
        n=min(len(line),rng.choice((1,2,2,2,3)))
        while n and tuple(line[-n:]) not in graph: n-=1
        if not n: return False
        token=rng.choice(graph[tuple(line[-n:])])
        if token=='$': return True
        line.append(token)
    return False


def sample(edges,source,motifs,rng):
    accepted=[]
    for _ in range(24000):
        line=[rng.choice(motifs)]
        i=rng.randrange(2)
        if not grow(edges[i],line,rng): continue
        line.reverse()
        if not grow(edges[1-i],line,rng): continue
        if not i: line.reverse()
        if len(set(line))<len(line)-1 or sum(map(syllables,line))!=10: continue
        if any(tuple(line[j:j+5]) in source for j in range(len(line)-4)): continue
        if line[-1] in 'a an the thy in and to as my but of by his at or for with'.split(): continue
        accepted.append(' '.join(line).capitalize())
        if len(accepted)>=45: break
    return accepted


if __name__=='__main__':
    scene=json.loads(Path(sys.argv[1]).read_text())['events']
    source=(Path(__file__).resolve().parents[2]/'corpus/shakespeare.txt').read_text()
    edges=fit(source)
    tokens=words(source)
    corpus=set(zip(*(tokens[i:] for i in range(5))))
    for e in scene:
        motifs=['watch','night','love','kiss'] if e['actual']=='watch' else ['fire','ashes','burn','flame','blame','bread']
        rng=random.Random(e['seed']*1000+e['next_day'])
        for i,t in enumerate(sample(edges,corpus,motifs,rng)):
            print(e['next_day'],i,t)
