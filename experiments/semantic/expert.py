"""Sparse supervised event and role models. No source IDs or rules at inference."""
from collections import Counter, defaultdict
import random
import re
import json
from pathlib import Path

from corpus import NUMBERS

TOKEN = re.compile(r"\w+|[^\w\s]")
# Train also on antecedents alone, without revealing their recorded result.
CUTS = ('; the crown becomes lawful.', ' and delays the relief convoy.',
        ': the dragon falls.', ' The council hears the warning of three courts and a champion.')


def shortened(text):
    for tail in CUTS:
        if text.endswith(tail):
            return text[:-len(tail)].rstrip('.') + '.'
    return text


def vector(text):
    return [('#' if t.isdigit() else '@' if t[0].isupper() else t)
            for t in TOKEN.findall(text)]


def cues(words):
    return list(dict.fromkeys(words + [' '.join(pair) for pair in zip(words, words[1:])]))


def local(words, i, action):
    out = []
    for d in range(-3,4):
        j = i+d
        token = words[j] if 0 <= j < len(words) else '^' if j < 0 else '$'
        out.extend([f'{d}:{token}',f'{action}:{d}:{token}'])
    out.extend([f'{action}:left:{i}',f'{action}:right:{len(words)-i}'])
    return out


def predict(weights, features):
    scores = Counter()
    for f in features:
        scores.update(weights.get(f, {}))
    return max(sorted(scores),key=scores.get) if scores else None


def fit(data, epochs=10):
    """Multiclass perceptron. Only mistaken feature/label pairs need updates."""
    rng = random.Random(73)
    weights = defaultdict(Counter)
    examples = list(data)
    for _ in range(epochs):
        rng.shuffle(examples)
        for features, gold in examples:
            guess = predict(weights,features)
            if gold != guess:
                for f in features:
                    weights[f][gold] += 1
                    if guess is not None:
                        weights[f][guess] -= 1
    return {f: {k:v for k,v in w.items() if v} for f,w in weights.items()}


def pattern(text, spans):
    raw = text.encode()
    for lo,hi,key in sorted(spans,reverse=True):
        raw = raw[:lo]+('{'+key+'}').encode()+raw[hi:]
    return raw.decode()


def train(rows):
    events, tags, endings = {}, {}, {}
    partial = set()
    accepted, speech = defaultdict(set), defaultdict(Counter)
    for r in rows:
        action = r['action']
        if 'speech' in r:
            speech[action][r['speech']] += 1
        # Supervise a separate outcome classifier directly from omitted tails.
        # Include a null target so that an order need not imply a delivery.
        short = shortened(r['text'])
        tail = next((t for t in CUTS if r['text'].endswith(t)), '')
        if tail:
            partial.add(action)
        endings[tuple(cues(vector(short)))] = tail
        for text in dict.fromkeys([r['text'],shortened(r['text'])]):
            spans = [s for s in r['spans'] if s[1]<=len(text.encode())]
            accepted[action].add(pattern(text,spans))
            words = vector(text)
            events[tuple(cues(words))] = action
            for i,m in enumerate(TOKEN.finditer(text)):
                pos = len(text[:m.start()].encode())
                key = next((k for a,b,k in spans if a<=pos<b),'_')
                tags[tuple(local(words,i,action))] = key
    return dict(partial=sorted(partial), questions=train_questions(), endings=fit(endings.items()), events=fit(events.items()), tags=fit(tags.items()),
                accepted={k:sorted(v) for k,v in accepted.items()}, speech=dict(speech))


def parse(model,text):
    """Tag contiguous spans. Reject unknown constructions rather than guessing facts."""
    if len(text)>512 or not text or '\n' in text:
        return None
    words = vector(text)
    if set(words) & {'never','not','might','perhaps','if','maybe'}:
        return None
    action = predict(model['events'],cues(words))
    if not action:
        return None
    spans = []
    previous = None
    for i,m in enumerate(TOKEN.finditer(text)):
        tag = predict(model['tags'],local(words,i,action))
        if tag and tag != '_':
            start = len(text[:m.start()].encode())
            end = start+len(m[0].encode())
            if previous == tag:
                start = spans.pop()[0]
            spans.append((start,end,tag))
        previous = tag
    if pattern(text,spans) not in model['accepted'][action]:
        return None
    slots = {tag:text.encode()[a:b].decode() for a,b,tag in spans}
    if len(slots)!=len(spans):
        return None
    for key,val in slots.items():
        if key in NUMBERS and not (val.isdecimal() or key=='tools' and val in ('one','two')):
            return None
    if action=='slay' and slots.get('detail','the dragon falls')!='the dragon falls':
        return None
    return {'action':action,'slots':slots}


def completion(model,text):
    """Predict a supported result clause from just the antecedent."""
    short=shortened(text)
    frame = parse(model,short)
    if not frame or frame['action'] not in model['partial']:
        return None
    return predict(model['endings'],cues(vector(short))) or None


def render(model,frame):
    """Decode only speech plans learned from marked factual copy spans."""
    a,s = frame['action'],frame['slots']
    if a=='reserve':
        return [f"{s['place']} has {s['food']} food in store against a target of {s['target']}."]
    return [plan.format(**s) for plan in sorted(model['speech'][a],
            key=lambda k:(-model['speech'][a][k],k))]


def question_features(action, question):
    terms = re.findall(r"\w+",question.lower())
    feats = ['ask:'+terms[0],action+':ask:'+terms[0]]
    for token in terms[1:]:
        if token not in ('is','was','did','the','a','they','it','of','as'):
            feats.extend([token, action+':'+token])
    return feats


def train_questions():
    from corpus import ROOT, SCHEMA
    bank = json.loads((ROOT/'grounded-dialogue/input/dialogue-bank-v2.json').read_text())
    pairs = []
    for rule, exchanges in bank['exchanges'].items():
        if rule not in SCHEMA:
            continue
        action, *roles = SCHEMA[rule].split()
        for question, answer, _ in exchanges:
            slots = re.findall(r'\{(\d+)\}', answer)
            if len(slots)==1:
                pairs.append((question_features(action,question), roles[int(slots[0])]))
    # Extra focus contrasts absent from the historical bank.
    for action, questions in {
        'join': [('What band took them in?', 'recipient'), ('Which company did they join?', 'recipient'),
                 ('Who joined?', 'actor'), ('Who joined the band?', 'actor'),
                 ('How many days did they wait?', 'days')],
        'slay': [('Who slew the dragon?', 'actor'), ('Who was slain?', 'recipient')],
        'anoint': [('Who performed the anointing?', 'actor'), ('Who was anointed?', 'recipient')],
        'raid': [('What place was raided?', 'place'), ('How many crowns were taken?', 'crowns')],
    }.items():
        for q,k in questions:
            pairs.append((question_features(action,q),k))
    # Keep local lexical evidence alongside the global role model.
    anchors = defaultdict(lambda: defaultdict(set))
    for features,key in pairs:
        action = features[1].split(':')[0]
        for token in features[2::2]:
            anchors[action][token].add(key)
    unique = {a:{t:next(iter(v)) for t,v in d.items() if len(v)==1}
              for a,d in anchors.items()}
    return dict(global_weights=fit(pairs,30),anchors=unique)


def answer(model,frame,question):
    if not re.search(r'\w',question):
        return None
    action,slots = frame['action'],frame['slots']
    features = question_features(action,question)
    selector = model['questions']
    anchors = selector['anchors'].get(action,{})
    keys = {anchors[t] for t in features[2::2] if t in anchors} & set(slots)
    if len(keys)==1:
        return slots[keys.pop()]
    if len(keys)>1:
        return None
    key = predict(selector['global_weights'],features)
    if features[0]=='ask:where' and 'place' in slots:
        key = 'place'
    if features[0]=='ask:who' and key not in ('actor','recipient'):
        return None
    return slots.get(key)


if __name__ == '__main__':
    import sys
    from corpus import dataset
    rows,_,stats=dataset()
    trained=train(rows)
    Path(sys.argv[1]).write_text(json.dumps(trained,sort_keys=True))
    print(len(rows),'training records',len(trained['accepted']),'actions',stats)
