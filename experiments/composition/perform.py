"""Render the recorded event graph. The lyric decoder sees only unordered vocabulary."""
from syntax import linearize
from lyric import Grammar
from pathlib import Path
import random,json,gzip,sys

CUES={
    'love':'love loves loved lover lovers dear kiss beloved',
    'faith':'faith god heaven prayer church holy pray worship',
    'exile':'banished exile away leave farewell gone parting',
    'letter':'letter letters oath promise vow faith false paper seal',
    'blood':'revenge blood wrong sword vengeance hate wound',
    'secret':'truth true sworn oath know knew secret late',
    'mercy':'mercy pardon forgive pity grace gentle',
    'loss':'death dead die grave grief tears mourn sorrow',
}

# Event-to-concept dictionary. Role sets are unordered. Spellings for three
# lexical gaps in the treebank (fled, punished, forgave) are supplied directly.
def concepts(e):
    actor=e['actor'].split()[0]
    target=e['target'].split()[0]
    k=e['kind']
    if k=='faith':
        return [dict(predicate='follow',agent=p,patient=c) for p,c in zip((actor,target),e['creeds'])]
    if k in ('letter','secret'):
        sender,receiver=(actor,target) if k=='letter' else (target,actor)
        content=dict(predicate='keep' if e.get('belief',e['truth']) else 'break',
                     agent=sender,patient='promise',anterior=True)
        claims=[dict(predicate='believe' if k=='letter' else 'learn',agent=receiver,content=content)]
        if k=='letter':
            claims.insert(0,dict(predicate='send',recipient=receiver,agent=sender,patient='letter'))
        return claims
    pred={'exile':'fled','loss':'die','love':'love','blood':'punished','mercy':'forgave'}[k]
    fact=dict(predicate=pred,agent=actor)
    if k in ('love','blood','mercy'): fact['patient']=target
    return [fact]


def structure(fact):
    def nominal(x):
        if x[0].isupper(): return ('NNP',x,{})
        return ('NN',x,{'det':('DT','the' if x=='promise' else 'a',{})})
    edges={}
    for field,rel in [('patient','obj'),('agent','nsubj'),('recipient','iobj')]:
        if field in fact: edges[rel]=nominal(fact[field])
    if 'content' in fact:
        edges['ccomp']=structure(fact['content'])
    if fact.get('anterior'):
        edges['aux']=('VBD','have',{})
        edges['mark']=('IN','that',{})
    return ('VBN' if fact.get('anterior') else 'VBD',fact['predicate'],edges)


def say(m,fact):
    words,trace=linearize(m,structure(fact))
    s=' '.join(words)
    return dict(text=s[0].upper()+s[1:]+'.',facts=fact,trace=trace)


def performance(row,branch,syntax,grammar):
    cast={'Rose Rillbank','Willem Gannet'}
    episodes=[]
    used=set()
    tail=[]
    rng=random.Random(400)
    for e in row[branch]:
        if {e['actor'],e['target']}!=cast: continue
        narration=[say(syntax,f) for f in concepts(e)]
        verse,tail=grammar.generate(set(CUES[e['kind']].split()),rng,used,tail)
        episodes.append(dict(event=e,record=narration,verse=verse))
    return episodes


if __name__=='__main__':
    history,out=map(Path,sys.argv[1:])
    row=next(r for r in map(json.loads,history.open()) if r['case']==400 and r['arm']==1)
    m=json.load(gzip.open(out/'syntax.gz'))
    g=Grammar(json.load(gzip.open(out/'lyric.gz')))
    results={k:performance(row,k,m,g) for k in ['events','early_discovery']}
    (out/'raw.json').write_text(json.dumps(results,indent=2)+'\n')
    for k,scenes in results.items():
        print(k)
        for s in scenes: print(s['event']['year'],*[f['text'] for f in s['record']], '|',s['verse']['text'])
