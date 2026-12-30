import samples
from perform100 import *

def measure(reader,books,key,masked):
    data=[]
    for w in books:
        y=target(w['private'],w['role'],w['motive'])
        p=reader.read(w[key],masked)
        data.append((y,p>=.5))
    y,p=np.stack(data).transpose(1,0,2)
    def balanced(i,mask):
        return float(np.mean([np.mean(p[mask & (y[:,i]==v),i]==v) for v in (0,1)]))
    f=[]
    for i in range(3,len(LABELS)):
        if 0<y[:,i].sum()<len(y):
            f.append(2*(y[:,i]*p[:,i]).sum()/(y[:,i]+p[:,i]).sum())
    return dict(audience=balanced(0,np.ones(len(y),bool)),
                future=balanced(1,y[:,0]==1),dead=balanced(2,y[:,0]==0),
                event_macro_f1=float(np.mean(f)))

if __name__=='__main__':
    path,samples.weather=map(Path,sys.argv[1:])
    poet=author(path)
    books=[b for seed in range(65,69) for case,events in samples.history99(seed)
           for b in century(poet,events,case)[0]]
    (path/'test.json').write_text(json.dumps(books))
    reader=Reader(path/'outside4.json')
    print(json.dumps(dict(books=len(books),results={mode:{
        k:measure(reader,books,k,mode=='masked') for k in ('draft','previous','final')}
        for mode in ('full','masked')}),indent=2))
