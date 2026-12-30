"""Learn a class n-gram transducer and event vocabulary. No reply targets from #103."""
from pathlib import Path
from collections import Counter,defaultdict
import math,re,json,sys,hashlib,gzip,random
ROOT=Path(__file__).resolve().parents[2]
SOURCES={
'Anne-of-Green-Gables_45':'7e82cba3be98da27df4024555e45391f8d4f7b1d',
'Great-Expectations_1400':'344f6b75b5132d90a96d023b55127b9ea9387130',
'The-Adventures-of-Sherlock-Holmes_1661':'70349ec04e577406123e9d89af4863cd610ccc1e',
'The-Secret-Garden_113':'9e17d9bb140a1c75f20071b11e3d10219a4510f1',
'Treasure-Island_120':'5489be98377a7b4bac93b55bfb518d17cae6e68b',
'The-Adventures-of-Tom-Sawyer_74':'39e01069b321f74c4245df1a0ee5f82a0c591931'}
FOOD=set('milk tea coffee wine water soup potatoes potato meat cake ham fish bacon eggs egg beef chicken cheese butter fruit bread oats honey porridge toast rice sugar salt pepper biscuits pudding apples jam flour ale beer supper dinner breakfast lunch'.split())
FUNC=set('i me you my your his her our their its the a an and but or with without for from into to at by on in out of about after before still once again always then now often sometimes only yet just ever never not all some little more no much so too very quite'.split())
def clauses(src,tags):
 for repo,digest in SOURCES.items():
    raw=(src/(repo.split('_')[-1]+'.txt')).read_bytes()
    assert hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()==digest
    text=raw.decode('utf8').replace('\r','').split('*** START OF THIS PROJECT GUTENBERG EBOOK')[1].split('\n',1)[1]
    text=re.split(r'(?im)^(?:\*\*\* END OF|End of the Project Gutenberg EBook)',text)[0]
    text=text.replace('’',"'").replace('“','"').replace('”','"')
    for block in text.split('\n\n'):
        for line in re.split(r'[.!?;:"—]|--',block):
            w=re.findall(r"[a-z]+(?:'[a-z]+)*",line.lower())
            if not 2<=len(w)<=19:continue
            cls=[]
            for j,x in enumerate(w):
                options=tags.get(x,{'?':1})
                label=max(options,key=options.get)
                if x in ('he','she','we','they'):c='S'
                elif x in ('him','them','us'):c='O'
                elif x in FOOD:c='F'
                elif x in FUNC:c=x
                elif label in ('VBD','VB','VBP','VBZ') or x.endswith('ed'):c='V'
                elif label=='NNP':c='S' if j==0 else 'O'
                elif label.startswith('NN'):c='N'
                elif label=='JJ':c='J'
                else:c='?'
                cls.append(c)
            yield w,cls

def compact(counts):
    model={}
    for ctx,dist in counts.items():
        if len(ctx)>1 and sum(dist.values())<15:continue
        items={w:n for w,n in dist.items() if n>=3 or len(ctx)<=1}
        if items:model[' '.join(ctx)]=items
    return model

def fit(src,base,out):
    tags=json.load(gzip.open(base/'tomorrow.gz'))['syntax']['tags']
    books=json.loads((base/'inner-train.json').read_text())
    assert {b['seed'] for b in books}==set(range(32))
    corpus=list(clauses(src,tags))
    rng=random.Random(104)
    rng.shuffle(corpus)
    counts=defaultdict(Counter)
    lexical=defaultdict(Counter)
    signal=defaultdict(Counter)
    # Each cohort receives a distinct fourth of the novel material. Assign
    # passages to lives by shared topic, upweighting personally salient text.
    transitions=defaultdict(Counter)
    position=defaultdict(Counter)
    foods=Counter()
    stats=[]
    for gen,year in enumerate([20,45,70,95]):
        cohort=[b for b in books if b['year']==year]
        for b in cohort:
            kinds=[e['kind'] for e in b['plan'] if e.get('year') is not None]
            for a,z in zip(kinds,kinds[1:]+['$']):transitions[a][z]+=1
            for e,l in zip(b['plan'],b['final']):
                if e.get('year') is None:continue
                seq=re.findall("[a-z]+",l.lower())
                signal[e['kind']].update(x for x in seq if len(x)>3 and
                    x not in {e['actor'].split()[0].lower(),e['target'].split()[0].lower()})
        batch=corpus[gen::4]
        personal=0
        for idx,(words,classes) in enumerate(batch):
            b=cohort[idx%len(cohort)]
            overlap=set(words)&{e['kind'] for e in b['history']}
            personal+=bool(overlap)
            weight=(1+int('i' in words)*2)*(1+bool(overlap))
            if 'V' in classes and 'i' in classes:
                for j,c in enumerate(classes):
                    position[c][round(4*j/(len(classes)-1))]+=weight
            for j,c in enumerate(classes):
                if c=='F':foods.update(words[max(0,j-4):j])
            ctx=['^']
            for word,c in zip(words+['$'],classes+['$']):
                if c=='?':
                    ctx=[]
                    continue
                for n in range(min(len(ctx),3)+1):
                    counts[tuple(ctx[len(ctx)-n:])][c]+=weight
                ctx.append(c)
            # Lexical preferences for function words after predicates.
            for a,z in zip(words,words[1:]):
                if z in FUNC:lexical[a][z]+=weight
        stats.append(dict(year=year,lives=len(cohort),clauses=len(batch),matched=personal,
                          tokens=sum(len(w) for w,_ in batch),contexts=len(counts)))
    grammar=json.loads((ROOT/'docs/grammar.json').read_text())
    verbs={v for group in grammar['verbs'].values() for v,_,_ in group}
    verbs.update('ate had tasted drank took kept held shared left gave used sat missed remember forgot know called said think lost was am is'.split())
    prefs={v:dict(lexical[v].most_common(10)) for v in sorted(verbs)}
    # The event channel sees unordered words only. Emission vocabulary is
    # restricted to the verified case-government lexicon from #102.
    events={k:[[v,p,signal[k][v]] for v,p,_ in group] for k,group in grammar['verbs'].items()}
    def write(name,data):
        raw=json.dumps(data,separators=(',',':'),sort_keys=True)+'\n'
        (out/name).write_text(raw)
        print(name,len(raw))
    model=compact(counts)
    write('spoken.json',dict(transitions=transitions,position=position,food={v:foods[v] for v in sorted(verbs)},words=prefs,events=events,stats=stats,ng={k:m for k,m in model.items() if len(k.split())<3}))
    write('context.json',{k:m for k,m in model.items() if len(k.split())==3})
    print(stats)
if __name__=='__main__':fit(*map(Path,sys.argv[1:]))
