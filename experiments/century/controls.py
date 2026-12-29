"""Paired replay under error-free handover. All four histories stay in one split."""
from inheritance import *

def compare(original,faithful,out):
    scores=defaultdict(Counter)
    base=json.loads((out/'experts.json').read_text())
    augmented=json.loads((out/'experts.json').read_text())
    with (out/'contrasts.jsonl').open('w') as f:
        for seed in range(51000,51080):
            a,b=load(original,seed),load(faithful,seed)
            split='train' if seed<SPLIT else 'test'
            for arm,(pair,fixed) in enumerate(zip(a,b)):
                count=scores[['peace','war'][arm]]
                first=None
                changed=False
                for q in range(401):
                    for side in (0,1):
                        r,t=pair[side][q],fixed[side][q]
                        assert t.report==t.original
                        if r.report!=r.original and first is None: first=q
                    for side in (0,1):
                        r,t=pair[side][q],fixed[side][q]
                        if first is None: assert r==t
                        if t.action<0 or r.action<0: continue
                        if r.gen==0 and t.gen==0: assert r==t
                        count['joint_decisions']+=1
                        if r.action!=t.action:
                            changed=True
                            count['changed_action']+=1
                        if r.newvow!=t.newvow: count['different_vow_state']+=1
                        if (private(r),r.action)==(private(t),t.action): continue
                        count['different_training_pair']+=1
                        def sample(row):
                            return dict(features=private(row),label=ACT[row.action])
                        f.write(json.dumps(dict(seed=seed,split=split,arm=arm,side=side,q=q,
                          ordinary=sample(r),faithful=sample(t)))+'\n')
                        if split=='train':
                            update(augmented['character'],private(t),t.action,6)
                        else:
                            for condition,row in [('ordinary',r),('faithful',t)]:
                                m=scores[condition+'_changed_examples']
                                m['n']+=1
                                for name,model in [('baseline',base),('augmented',augmented)]:
                                    m[name]+=best(probs(model['character'],private(row)))==row.action
                count['histories_with_error']+=first is not None
                count['histories_with_changed_action']+=changed
    (out/'augmented-character.json').write_text(json.dumps(augmented['character']))
    (out/'controls.json').write_text(json.dumps(scores,indent=2)+'\n')
    print(scores)


if __name__=='__main__':
    compare(*map(Path,sys.argv[1:]))
