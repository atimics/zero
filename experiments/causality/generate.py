"""Unfiltered local 5M transformer diagnostic for ZERO 115. No training."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'zero.asynchronous-library.neural/v1'
SETTINGS = dict(count=128, temperature=.7, top_k=40,
                repetition_penalty=1.0, use_cache=True)
MODEL_DIGEST = 'f0d0a7f49cd6b2c8936124c50292959642cf58ab90b32ea90da84080a1c5b8b5'
TOKENIZER_DIGEST = '90cdcc504c5311586cbe1f9c27b402e11c57ba5475521536f28beb6762939d43'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':'))

def stable_seed(world_seed, manuscript_id):
    # Both histories use the exact same generator seed for this identity.
    return int(digest(canonical([world_seed, manuscript_id, 'ink']))[:16], 16) >> 1

def line(items):
    return ' | '.join(str(x).replace('\n', '\\n') for x in items)

def build_prompt(tokenizer, observation, limit=896):
    """One fixed, auditable observation serializer; no references/answers."""
    required = {'author', 'year', 'patron', 'notices', 'received'}
    if set(observation) != required:
        raise ValueError('unexpected observation fields')
    notes = []
    for note in observation['notices']:
        if set(note) != {'id','t','subject','verb','object','source','witness','side'}:
            raise ValueError('unexpected notice fields')
        notes.append(line([note['id'], 'witnessed' if note['witness'] else 'reported',
                           note['subject'], note['verb'], note['object']]))
    copies = observation['received']
    headers, texts = [], []
    for copy in copies:
        if set(copy) != {'id','author','year','text','claims','forbidden','via','deliveryId'}:
            raise ValueError('unexpected copy fields')
        if copy['year'] >= observation['year']:
            raise ValueError('future manuscript')
        headers.append(line([copy['author'], copy['year'], copy['via'],
                             'forbidden' if copy['forbidden'] else 'in circulation']))
        texts.append(copy['text'])
    header = line([observation['author'], observation['year'], observation['patron']])
    selected, excerpts = [], [''] * len(copies)

    def render():
        parts = [header, '\nNotes:'] + [notes[i] for i in selected]
        parts += ['\nReceived manuscripts:']
        for title, excerpt in zip(headers, excerpts, strict=True):
            parts.extend([title, excerpt])
        return '\n'.join(parts) + '\n\nManuscript:\n'

    def length():
        return len(tokenizer.encode(render()).ids)

    if length() > limit:
        raise ValueError('metadata exceeds model context')
    # Preserve every copy header. Allocate roughly half the remaining context
    # to witnessed/reported notes, the other half to exact received excerpts.
    note_limit = length() + (limit - length()) // 2 if copies else limit
    for i in range(len(notes)):
        selected.append(i)
        if length() > note_limit:
            selected.pop()

    # Every excerpt is a literal contiguous prefix of the received text; equal
    # increments avoid selecting attractive sentences or favoring one book.
    while True:
        advanced = False
        for i, text in enumerate(texts):
            old = excerpts[i]
            if len(old) == len(text):
                continue
            excerpts[i] = text[:len(old)+16]
            if length() <= limit:
                advanced = True
            else:
                excerpts[i] = old
        if not advanced:
            break

    # Fill remaining capacity with whole extra notices where possible.
    for i in range(len(notes)):
        if i in selected:
            continue
        previous = selected[:]
        selected = sorted(selected+[i])
        if length() > limit:
            selected = previous
    prompt = render()
    ids = tokenizer.encode(prompt).ids
    if not ids or len(ids) > limit:
        raise AssertionError('prompt budget')
    material = dict(notices=[observation['notices'][i]['id'] for i in selected],
                    totalNotices=len(notes),
                    received=[dict(id=c['id'], characters=len(e), excerptSha256=digest(e))
                              for c,e in zip(copies,excerpts,strict=True)])
    return prompt, ids, material

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('receipt', type=Path)
    p.add_argument('--only-mera', action='store_true',
                   help='Predeclared smoke panel: both Mera manuscripts, not the full 32')
    a=p.parse_args()
    checkpoint=ROOT/'models/subword/5m-1024.pt'
    tokenizer_path=ROOT/'experiments/subword-scaling/tokenizer.json'
    if sha(checkpoint)!=MODEL_DIGEST or sha(tokenizer_path)!=TOKENIZER_DIGEST:
        p.error('frozen checkpoint/tokenizer hash mismatch')
    pair=json.loads(a.receipt.read_text())
    if pair['schema']!='zero.asynchronous-library/v1':
        p.error('unsupported receipt')
    # Do not import model dependencies before validating the input contract.
    sys.path.insert(0,str(ROOT/'scripts'))
    import torch
    import tokenizers
    from tokenizers import Tokenizer
    from subword_model import create,sample
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['config']['context']!=1024 or state['step']!=11800:
        p.error('unexpected checkpoint configuration')
    model=create(state['config']).eval()
    model.load_state_dict(state['model'])
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    runtime={'python':platform.python_version(),'torch':torch.__version__,
             'tokenizers':tokenizers.__version__,'numpy':__import__('numpy').__version__,
             'device':'cpu','threads':2,'deterministic':True}
    code={name:sha(ROOT/name) for name in ['experiments/causality/generate.py',
                                      'scripts/subword_model.py','scripts/zero_torch.py']}
    emitted=0
    for branch in pair['schedules']:
        if branch['label'] not in ['before','after']:
            continue
        for work in branch['works']:
            if a.only_mera and work['author']!='Mera Rillbank':
                continue
            obs=work['observation']
            if digest(canonical(obs))!=work['observationHash']:
                raise ValueError('observation hash mismatch')
            prompt,prompt_ids,material=build_prompt(tokenizer,obs)
            seed=stable_seed(pair['seed'],work['id'])
            raw,ids=sample(model,tokenizer,prompt,seed=seed,return_tokens=True,**SETTINGS)
            if ids[:len(prompt_ids)]!=prompt_ids or len(ids)!=len(prompt_ids)+SETTINGS['count']:
                raise AssertionError('sample trace differs')
            generated=ids[len(prompt_ids):]
            row=dict(schema=VERSION,panel='mera-only' if a.only_mera else 'all-32',
                     schedule=branch['label'],seed=pair['seed'],worldFamily=pair['initialHash'],
                     manuscriptId=work['id'],author=work['author'], inputHash=work['observationHash'],
                     sourceReceiptSha256=sha(a.receipt),rulesHash=pair['rulesHash'],
                     checkpointSha256=MODEL_DIGEST,tokenizerSha256=TOKENIZER_DIGEST,modelStep=state['step'],
                     parameters=sum(p.numel() for p in model.parameters()), runtime=runtime, codeSha256=code,
                     decodeSettings=SETTINGS|{'seed':seed},prompt=prompt,promptSha256=digest(prompt),
                     material=material,promptTokenIds=prompt_ids,generationTokenIds=generated,
                     continuation=tokenizer.decode(generated,skip_special_tokens=False),
                     fullDecoded=raw,fullDecodedWithSpecialTokens=tokenizer.decode(ids,skip_special_tokens=False))
            print(json.dumps(row,ensure_ascii=False,separators=(',',':')),flush=True)
            emitted+=1
    if emitted!=(2 if a.only_mera else 32):
        raise ValueError('incomplete panel')

if __name__=='__main__':
    main()
