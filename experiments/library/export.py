"""Export #102's public performance, sparse diction and compact phrase grammar."""
import json,sys,gzip,random
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments/expression'))
from diction import extract,acquire,arrangements
src=Path(sys.argv[1])
def read(name):return json.loads((src/name).read_text())
def save(name,obj):
    data=json.dumps(obj,separators=(',',':'),ensure_ascii=False)+'\n'
    print(name,len(data))
    (root/'docs'/name).write_text(data)
keys=['author','year','role','recipient','history','estate','dispute','final','plan']
save('lives.json',[[{k:b[k] for k in keys} for b in branch['books']] for branch in read('books102.json').values()])
model=read('inner3.json')
save('diction.json',{k:dict(sorted(c.items(),key=lambda x:-x[1])[:125]) for k,c in model['learned'].items()})
tags=json.load(gzip.open(src/'tomorrow.gz'))['syntax']['tags']
patterns,images=extract(json.load(gzip.open(src/'phrases.gz')),tags)
gov=acquire(read('inner-books.json'),tags)
rng=random.Random(103)
# Preserve household vocabulary even if it was rare in the training library.
objects=set('cup comb letter key needle cloak spoon bread table hand fire light house door water morning night mother child'.split())
chosen=[i for i in images if set(i[0]) & objects]
chosen+=rng.sample([i for i in images if not set(i[0]) & objects],700)
save('grammar.json',dict(verbs=gov,patterns=[[w,a,b,v] for w,_,_,_,a,b,v in patterns],
   imagery=[' '.join(i[0]) for i in chosen],layout=[[a,c] for a,b,c,_,_ in rng.sample(arrangements(),240)]))
save('reader.json',{k:round(w,6) for k,w in model['weights'].items() if abs(w)>.04})
