"""Audit frozen receipt and every generated ID, without invoking inference."""
import argparse
import gzip
import json
from pathlib import Path
from generate import build_prompt, digest, canonical, sha, stable_seed, ROOT, SETTINGS, MODEL_DIGEST, TOKENIZER_DIGEST

def verify(receipt, samples):
    if not __debug__:
        raise RuntimeError('token audit requires standard Python (no -O)')
    from tokenizers import Tokenizer
    tokenizer_path=ROOT/'experiments/subword-scaling/tokenizer.json'
    if sha(tokenizer_path)!=TOKENIZER_DIGEST or sha(ROOT/'models/subword/5m-1024.pt')!=MODEL_DIGEST:
        raise ValueError('frozen model or tokenizer hash mismatch')
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    pair=json.loads(receipt.read_text())
    expected={(r['label'],w['id']):w for r in pair['schedules'] if r['label'] in ('before','after') for w in r['works']}
    opener=gzip.open if samples.suffix=='.gz' else open
    same_context={}
    seen=set()
    paired={}
    with opener(samples,'rt',encoding='utf-8') as handle:
        for line in handle:
            row=json.loads(line)
            key=(row['schedule'],row['manuscriptId'])
            if key in seen or key not in expected:
                raise ValueError('unexpected or duplicate sample')
            seen.add(key)
            w=expected[key]
            assert row['panel']=='all-32'
            assert row['sourceReceiptSha256']==sha(receipt)
            assert row['worldFamily']==pair['initialHash'] and row['rulesHash']==pair['rulesHash']
            assert row['seed']==pair['seed'] and row['author']==w['author']
            assert row['inputHash']==digest(canonical(w['observation']))==w['observationHash']
            assert row['checkpointSha256']==MODEL_DIGEST and row['tokenizerSha256']==TOKENIZER_DIGEST
            assert all(sha(ROOT/name)==value for name,value in row['codeSha256'].items())
            assert row['decodeSettings']==SETTINGS|{'seed':stable_seed(pair['seed'],w['id'])}
            prompt,prefix,material=build_prompt(tokenizer,w['observation'])
            assert row['prompt']==prompt and row['promptSha256']==digest(prompt)
            assert row['promptTokenIds']==prefix and row['material']==material
            ids=row['generationTokenIds']
            assert len(ids)==SETTINGS['count'] and all(type(i)is int and 0<=i<2048 for i in ids)
            assert row['continuation']==tokenizer.decode(ids,skip_special_tokens=False)
            assert row['fullDecoded']==tokenizer.decode(prefix+ids)
            assert row['fullDecodedWithSpecialTokens']==tokenizer.decode(prefix+ids,skip_special_tokens=False)
            # In a deterministic frozen runtime same input/seed must have
            # identical output. Branch identity is not a model input.
            context=(tuple(prefix),row['decodeSettings']['seed'])
            if context in same_context:
                assert ids==same_context[context]
            same_context[context]=ids
            paired.setdefault(w['id'],{})[row['schedule']]=row
    assert seen==set(expected) and len(seen)==32
    changed_inputs=changed_prompts=changed_generations=0
    for rows in paired.values():
        a,b=rows['before'],rows['after']
        assert a['decodeSettings']==b['decodeSettings']
        changed_inputs+=a['inputHash']!=b['inputHash']
        changed_prompts+=a['promptTokenIds']!=b['promptTokenIds']
        changed_generations+=a['generationTokenIds']!=b['generationTokenIds']
        if a['inputHash']==b['inputHash']:
            assert a['promptTokenIds']==b['promptTokenIds'] and a['generationTokenIds']==b['generationTokenIds']
    return {'samples':len(seen),'distinctPromptSeedPairs':len(same_context),
            'exactGeneratedTokens':len(seen)*SETTINGS['count'],
            'pairedChangedObservations':changed_inputs,'pairedChangedPrompts':changed_prompts,
            'pairedChangedGenerations':changed_generations}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('receipt',type=Path)
    p.add_argument('samples',type=Path)
    a=p.parse_args()
    print(json.dumps(verify(a.receipt,a.samples),indent=2))
