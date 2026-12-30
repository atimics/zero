from life import *

def render(m,a,pair,people,events):
    turns=[]
    h=()
    for day,kind,i,u,prob in events:
        item=obj(ITEM[i])
        lines=[]
        if kind=='say':
            act=SPECIAL[u-N] if u>=N else a.catalog[u]['mode']
            if u<N: lines=[a.catalog[u]]
            if u==PLEDGE: lines=[old.act(m,'surrender',item,modal='will')]
            if u==REVEAL:
                prop=(('worn','patched'),('hidden','open'))[i][pair[i][0]]
                lines=[surface(m,('JJ',prop,dict(nsubj=item,cop=('VBZ','be',{}))))]
        if kind=='give':
            act='give' if u else 'keep'
            lines=[old.act(m,act,item)]
        if kind=='bid':
            act=ACTIONS[u]
            lines=realize(m,h,act)
            h+=(act,)
        turns.append(dict(day=day+1,speaker=CAST[i],action=act,lines=lines,probability=prob))
        if act in ('trial','call'):
            for k,w in old.OWNER.items():
                if act=='call' and w!=CAST[len(h)%2]: continue
                lines=old.show(m,k,old.bundle(people[w]['private'],k))
                turns.append(dict(day=day+1,speaker=w,action='exhibit',lines=lines))
    return dict(turns=turns,settlement=outcome(h,pair) if h else None)

if __name__=='__main__':
    out=Path(sys.argv[1])
    m=json.load(gzip.open(out/'tomorrow.gz'))
    people,pairs=deals()
    a=Lives(m,pairs)
    _,_,_,(events,b,give,broken,_)=a.play(np.arange(2),trace=True)
    result={}
    for j,key in enumerate(old.BRANCHES):
        result[key]=d=render(m,a,pairs[j],people[j],events[j])
        d.update(credibility=b.trust[:,j].tolist(),broken=broken[:,j].tolist())
        print(key)
        for t in d['turns']:
            print(t['day'],t['speaker'],' '.join(l['text'] for l in t['lines']) or '['+t['action']+']')
    (out/'meetings.json').write_text(json.dumps(result,indent=1)+'\n')
