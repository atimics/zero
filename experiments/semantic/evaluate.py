"""Reproducible blind-text replay. Compare with annotations only after inference."""
import argparse
import json
import re
from pathlib import Path
from corpus import ROOT, SCHEMA, dataset, rehearsal
from expert import CUTS, answer, completion, parse, shortened
from memory import Memory, ranker


def exact(model,rows):
    correct = 0
    for row in rows:
        frame = parse(model,row['text'])
        correct += frame == dict(action=row['action'],slots=row['slots'])
    return [correct,len(rows)]


def evaluate(model, rank=None):
    training, accounts, counts = dataset()
    seen = {r['text'] for r in training}
    novel = [r for r in accounts if r['text'] not in seen]
    probes = list(rehearsal('grammar-test.jsonl'))
    scores = dict(simulator_exact=exact(model,accounts), unseen_exact=exact(model,novel),
                  authored_exact=exact(model,probes))
    swaps, tails = [], []
    for row in probes:
        s = row['slots']
        if 'actor' in s and 'recipient' in s:
            swapped = dict(s,actor=s['recipient'],recipient=s['actor'])
            raw = row['text'].encode()
            for lo,hi,k in sorted(row['spans'],reverse=True):
                raw = raw[:lo]+swapped[k].encode()+raw[hi:]
            swaps.append(dict(text=raw.decode(),action=row['action'],slots=swapped))
        prompt = shortened(row['text'])
        if prompt != row['text']:
            predicted = completion(model,prompt)
            tails.append(dict(prompt=prompt,result=predicted,
                              correct=predicted==next(t for t in CUTS if row['text'].endswith(t))))
    scores['role_reversal'] = exact(model,swaps)
    scores['masked_outcome'] = [sum(r['correct'] for r in tails),len(tails)]
    contrasts = json.loads((ROOT/'grounded-dialogue/input/question-contrasts.json').read_text())
    questions = []
    for rule,(q,template) in contrasts['questions'].items():
        action,*roles = SCHEMA[rule].split()
        role = roles[int(re.search(r'\d',template)[0])]
        row = next(r for r in probes if r['action']==action)
        frame = parse(model,row['text'])
        value = answer(model,frame,q) if frame else None
        questions.append(dict(question=q,source=row['text'],expected=row['slots'][role],actual=value))
    scores['question_focus'] = [sum(q['actual']==q['expected'] for q in questions),len(questions)]

    # Each ID is unique only in its source world. Replay chronologically.
    worlds = {}
    for row in sorted(accounts,key=lambda r:(r['world'],r['day'],r['source'])):
        w = row['world']
        if w not in worlds:
            worlds[w] = Memory(model,w,rank)
        worlds[w].ingest(w,row['day'],row['source'],row['text'])
    memories = worlds[1901]
    roster = memories.recall('join','actor',recipient='The Unpaid Company')
    examples = [e for e in memories.history if e['action'] in ('join','fund','reserve')]
    focus = next(e for e in examples if e['action']=='join')
    replies = {q:answer(model,focus,q) for q in
               ('Who joined?','Who did they join?','Where did they look for food?',
                'How many days did they wait?','Which band did they join?', 'What company did they join?', 'Who joined the company?', 'Where were they looking?')}
    demo = Memory(model,'hypothetical',rank)
    for i,text in enumerate([
        "Silver Covenant's courier reaches Star Oath: war now binds the two courts.",
        "Star Oath's courier reaches Silver Covenant: peace now binds the two courts.",
        'Mara Venn anoints Tomas Rill of The Silver Court; the crown becomes lawful.',
        'Tomas Rill anoints Mara Venn of The Silver Court; the crown becomes lawful.',
    ]):
        demo.ingest('hypothetical',i+1,str(i),text)
    return dict(filters=counts, scores=scores, training_rows=len(training),
                training_observations=sum('world' in r for r in training),
                train_worlds=sorted({r['world'] for r in training if 'world' in r}),
                evaluation_worlds=sorted(worlds), ranker='ZERO 301-0' if rank else 'frequency',
                observed_examples=examples, company_history=roster, focus=replies,
                hypothetical=demo.history, contrast_probes=questions, masked=tails,
                observed_replay={w:m.history for w,m in worlds.items()})


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('model',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--zero',nargs=2,metavar=('PIECES','CHECKPOINT'))
    args=ap.parse_args()
    report=evaluate(json.loads(args.model.read_text()),ranker(*args.zero) if args.zero else None)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(report['scores'],report['focus'])
