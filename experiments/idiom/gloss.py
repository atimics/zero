"""Describe all featured expressions by their learned associations."""
from learn95 import *

def inspect95(path):
    langs,archive=load95(path/'idiom8.json')
    records=json.loads((path/'meetings95.json').read_text())
    bank={form['id']:form for form in archive['bank'].values()}
    def depth(form):
        return 1+max((depth(bank[k]) for k in form['parents']),default=0)
    glossary=[]
    for key,game in records.items():
        for t in game['turns']:
            if t['action']!='invention': continue
            form=t['lines'][0]
            text=form['text']
            i=CAST.index(t['speaker'])
            d=langs[2*(t['day']-1)+i]
            base=(d.base[:4]+1)/(d.base[4]+2)
            pred=d.decode([text])[0]
            gloss=dict(branch=key,speaker=t['speaker'],day=t['day'],text=text,
                       generation=form['gen'],depth=depth(form),uses=d.usage[text],
                       parents=[bank[j]['text'] for j in form['parents']],
                       baseline=base.tolist(),estimate=pred.tolist())
            glossary.append(gloss)
    return glossary

if __name__=='__main__':
    print(json.dumps(inspect95(Path(sys.argv[1])),indent=2))
