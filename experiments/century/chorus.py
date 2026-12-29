"""Deterministic, constrained decoding. No manual choices between test outputs."""
from inheritance import *
from poet import tokens, five, fit as fit_edges
from antiphon import learn,chant
from itertools import product
import gzip, random, math, re

# Open vocabulary within grammatical roles. The scene controls the available imagery.
CLAIM=['silence','a letter','a confession','a vow','a rejection','an attempt at repair']
SIGNS=['silence hush blank','letter message page','secret kiss confession','oath vow promise',
       'fire ash cinder','pardon olive peace']
PAST=['held your tongue|gave no answer','wrote at dawn|sent your word|wrote by night',
      'spoke of love|gave your heart|named your love','pledged your hand|swore your faith|gave your word',
      'burned the letter|fed the fire|chose the flame','asked for peace|begged forgiveness|sought a pardon']


def fit():
    counts=Counter()
    banned=set()
    for title in ('shakespeare','blake'):
        text=(Path(__file__).resolve().parents[2]/'corpus'/(title+'.txt')).read_text()
        banned.update(five(tokens(text)))
        for line in text.splitlines():
            w=['^']+tokens(line)+['$']
            for j in range(1,len(w)):
                for n in range(1,min(3,j+1)+1): counts[' '.join(w[j+1-n:j+1])]+=1
    return counts,banned


def syllable(w):
    return max(1,len(re.findall('[aeiouy]+',w))-int(w.endswith('e') and not w.endswith('le')))


class Voice:
    def __init__(self,seed,model):
        self.count,self.banned=model
        self.rng=random.Random(seed)
        self.used=set()
        self.tail=[]
        self.seen=Counter()

    def score(self,t):
        w=['^']+t+['$']
        s=0
        for i in range(1,len(w)):
            u=self.count[w[i]]
            b=self.count[' '.join(w[i-1:i+1])]
            g=self.count[' '.join(w[i-2:i+1])] if i>=2 else 0
            s+=math.log(1+b/(1+u*.004))+.65*math.log(1+g)
        return s/len(t)-.38*abs(10-sum(map(syllable,t)))-.55*self.seen[t[-1]]

    def line(self,*patterns):
        candidates={}
        for pattern in patterns:
            parts=re.split(r'\[([^]]+)\]',pattern)
            for choices in product(*(p.split('|') for p in parts)):
                line=''.join(choices)
                t=tokens(line)
                if line in self.used or not self.banned.isdisjoint(five(self.tail+t)): continue
                candidates[line]=self.score(t)-.64*math.log(-math.log(max(1e-12,self.rng.random())))
        if not candidates: raise ValueError('no valid path')
        winner=max(candidates,key=candidates.get)
        self.used.add(winner)
        t=tokens(winner)
        self.tail=(self.tail+t)[-4:]
        self.seen[t[-1]]+=1
        return winner


def choose(arms,model):
    # Follow the same household in both openings. Score the two founders'
    # bequests before the heirs learn their contents.
    options=[]
    for i in (0,1):
        scores=[]
        for pair in arms:
            r=next(x for x in pair[i] if x.changed)
            q=(r.date-1)//91
            if not r.date: scores.append(0); continue
            a,b=pair[i][q],pair[1-i][q]
            scores.append(probs(model['dramaturge'],archive(a,b))[1])
        options.append(sum(scores))
    return best(options)


def play(seed,arms,experts,poetics,pool):
    v=Voice(seed,poetics)
    i=choose(arms,experts)
    parent=arms[0][i][0]
    other=arms[0][1-i][0]
    title=parent.name.split()[-1]+' & '+other.name.split()[-1]
    sections=[]
    record=[]
    for arm,pair in enumerate(arms):
        chain=pair[i]
        arrival=next(r for r in chain if r.changed)
        heir=next(r for r in chain if r.gen==1 and r.age>=18)
        q=(arrival.date-1)//91 if arrival.date else 0
        writer=pair[1-i][q]
        item=heir.report
        motif='|'.join(SIGNS[item].split())
        weather=best(probs(experts['world'],public(heir,chain[heir.q-1])))
        forecast=best(probs(experts['character'],private(heir)))
        setting=['meadow|orchard|river','empty field|barren hill|stony ground','harvest|barley|flowering thorn'][weather]
        home=heir.town
        first=writer.name.split()[0]
        if arm==0:
            a=v.line(f'At {home} the [{setting}] [keeps|bears|wears] your name.',
                     f'The [{setting}] at {home} [knows|keeps] your name.')
            b=v.line(f'I [found|read|traced] your [{motif}] [in|beneath] the [lining of a coat|floorboards of the house|cover of a book].',
                     f'Your [{motif}] [slept|lay hidden] [underneath|among] the [linen|winter clothes|sheets].')
        else:
            a=v.line(f'At {home} they [weighed|counted|sold] the [bells|sails|ploughs] for [iron|guns|steel].',
                     f'The [drums|dead|troops] [came home|passed through] by [night|dawn] at {home}.')
            b=v.line(f'A [soldier|stranger|child] [brought|gave] me [back your|your last] [{motif}].',
                     f'I [held|weighed] your [{motif}] in my [open|empty|shaking] hand.')
        c=v.line(f'{first}, they [said|swore] you [{PAST[item]}].',
                 f'They [told me|swore that] you [{PAST[item]}], {first}.')
        if heir.discovered:
            d=v.line(f'The [ink|page|paper] [says|swears] you [{PAST[arrival.original]}].')
        elif arrival.debt:
            d=v.line('The [field|earth|land] is [still|yet] in [debt|pawn] for [what you did|that one night|a word].')
        elif forecast in (0,4):
            d=v.line('I [shut|closed|sealed] my [mouth|lips] and [let|bade] the [river|wind|church bell] [speak|answer].')
        else:
            d=v.line('I [dipped|laid] my [pen|hands] in [rain|wine|the river] [to reply|to answer you].')
        heading=['Peace','War'][arm]+f' opening · Year {heir.q//4+1} · {heir.name}'
        sections.append(dict(heading=heading,lines=[a,b,c,d]))
        record.append(dict(arm=arm,founder=parent.name,author=writer.name if arrival.date else None,
            inherited_day=arrival.q*91+1,source_day=arrival.date,original=CLAIM[arrival.original],
            handed_down=CLAIM[arrival.report],adult_account=CLAIM[item],correction=heir.discovered,
            field_claim=arrival.debt,projected_hunger=weather,projected_act=ACT[forecast],
            final_holder=chain[-1].name,final_generation=chain[-1].gen,final_account=CLAIM[chain[-1].report]))
    r=arms[1][i][-1]
    last='|'.join(SIGNS[r.report].split())
    surname=parent.name.split()[-1]
    e=v.line(
             f'They [gave|left] me [all the land|a house|a grave] and [called|named] me {surname}.',
             f'I [wear|bear] the name of {surname} [like a coat|like a wound|against my skin].')
    f=v.line(f'Who [left|gave] me [this|the] [{last}] [in my blood|beneath my tongue|inside my bones]?',
             f'Who [taught|bade] my [heart|blood] to [keep|repeat] [that|this] [{last}]?')
    sections.append(dict(heading='Century’s end · '+r.name,lines=[e,f]))
    sections.append(dict(heading='The two houses',lines=chant(v,pool)))
    return dict(seed=seed,title=title,sections=sections,evidence=record)


def markdown(plays):
    return '\n\n'.join('## '+p['title']+' · '+str(p['seed'])+'\n\n'+'\n\n'.join(
        '*'+s['heading']+'*\n\n'+'  \n'.join(s['lines']) for s in p['sections']) for p in plays)+'\n'


if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    experts=json.loads((out/'experts.json').read_text())
    weights,banned=fit()
    with gzip.open(out/'poet.json.gz','wt') as f: json.dump(weights,f)
    edges,_=fit_edges(Path(__file__).resolve().parents[2]/'corpus')
    with gzip.open(out/'edges.tsv.gz','wt') as f:
        for k,n in edges.items(): print(*k,n,file=f,sep='\t')
    pool=learn(edges,banned)
    plays=[play(seed,load(root,seed),experts,(weights,banned),pool) for seed in range(SPLIT,51080)]
    (out/'plays.json').write_text(json.dumps(plays,ensure_ascii=False,indent=2)+'\n')
    (out/'Tragedies.md').write_text(markdown(plays))
