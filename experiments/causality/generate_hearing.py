"""Run or audit the exact synthetic Crownless actor fixture through frozen ZERO."""
import argparse
import json
import platform
from pathlib import Path
import subprocess
import sys
from generate import ROOT, SETTINGS, MODEL_DIGEST, TOKENIZER_DIGEST, sha, digest, canonical

HERE=Path(__file__).resolve().parent
FIXTURE=HERE/'fixtures/crownless-observations.json'
SCHEMA='zero.crownless-neural/v1'
SOURCE_FILES=['experiments/causality/generate_hearing.py',
              'experiments/causality/crownless_adapter.mjs',
              'experiments/causality/generate.py',
              'scripts/subword_model.py','scripts/zero_torch.py']
CHECKPOINT=ROOT/'models/subword/5m-1024.pt'
TOKENIZER=ROOT/'experiments/subword-scaling/tokenizer.json'

def checked_inputs():
    if sha(CHECKPOINT)!=MODEL_DIGEST or sha(TOKENIZER)!=TOKENIZER_DIGEST:
        raise ValueError('frozen model/tokenizer hash mismatch')
    # The only source is the exact exporter fixture, serialized by the actual
    # Node adapter. No caller-provided free-form prompt or analyst journal.
    command=['node',str(HERE/'crownless_adapter.mjs')]
    adapted=json.loads(subprocess.check_output(command,input=FIXTURE.read_bytes(),cwd=ROOT))
    if len(adapted)!=2 or adapted[0]['samplingSeed']!=adapted[1]['samplingSeed']:
        raise ValueError('paired actor fixture required')
    for row in adapted:
        if row['schema']!='zero.crownless-account/v1' or digest(canonical(row['modelInput']))!=row['inputHash']:
            raise ValueError('adapter input hash mismatch')
    return adapted

def base_row(adapted,tokenizer,runtime):
    prompt=adapted['prompt']
    prompt_ids=tokenizer.encode(prompt).ids
    if not prompt_ids or len(prompt_ids)+SETTINGS['count']>1024:
        raise ValueError('fixture exceeds context budget')
    return dict(schema=SCHEMA,fixtureSha256=sha(FIXTURE),
                inputHash=adapted['inputHash'],provenance=adapted['provenance'],
                samplingSeed=adapted['samplingSeed'],
                prompt=prompt,promptSha256=digest(prompt),promptTokenIds=prompt_ids,
                checkpointSha256=MODEL_DIGEST,tokenizerSha256=TOKENIZER_DIGEST,
                runtime=runtime,codeSha256={p:sha(ROOT/p) for p in SOURCE_FILES},
                decodeSettings=SETTINGS|{'seed':int(adapted['samplingSeed'])})

def audit(path,adapted,tokenizer):
    if not __debug__:
        raise RuntimeError('token audit requires standard Python (no -O)')
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    assert len(rows)==len(adapted)==2
    for row,actor in zip(rows,adapted,strict=True):
        expected=base_row(actor,tokenizer,row['runtime'])
        assert all(row[key]==value for key,value in expected.items())
        assert row['modelStep']==11800 and row['parameters']==5049600
        ids=row['generationTokenIds'];prefix=row['promptTokenIds']
        assert len(ids)==SETTINGS['count'] and all(type(i)is int and 0<=i<2048 for i in ids)
        assert row['continuation']==tokenizer.decode(ids,skip_special_tokens=False)
        assert row['fullDecoded']==tokenizer.decode(prefix+ids)
        assert row['fullDecodedWithSpecialTokens']==tokenizer.decode(prefix+ids,skip_special_tokens=False)
    assert rows[0]['decodeSettings']==rows[1]['decodeSettings']
    return dict(samples=2,exactGeneratedTokens=2*SETTINGS['count'],
                identicalSamplingSeed=True,changedPrompt=rows[0]['promptTokenIds']!=rows[1]['promptTokenIds'],
                changedGeneration=rows[0]['generationTokenIds']!=rows[1]['generationTokenIds'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path,help='Audit stored first run without generating')
    args=p.parse_args()
    adapted=checked_inputs()
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(TOKENIZER))
    if args.audit:
        print(json.dumps(audit(args.audit,adapted,tokenizer),indent=2))
        return
    sys.path.insert(0,str(ROOT/'scripts'))
    import torch,tokenizers,numpy
    from subword_model import create,sample
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    state=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    if state['step']!=11800 or state['config']['context']!=1024:
        raise ValueError('unexpected model configuration')
    model=create(state['config']).eval()
    model.load_state_dict(state['model'])
    parameters=sum(p.numel() for p in model.parameters())
    if parameters!=5049600:
        raise ValueError('unexpected parameter count')
    runtime={'python':platform.python_version(),'torch':torch.__version__,
             'tokenizers':tokenizers.__version__,'numpy':numpy.__version__,
             'device':'cpu','threads':2,'deterministic':True}
    for actor in adapted:
        row=base_row(actor,tokenizer,runtime)
        prompt=row['prompt'];prefix=row['promptTokenIds']
        raw,ids=sample(model,tokenizer,prompt,return_tokens=True,**row['decodeSettings'])
        if ids[:len(prefix)]!=prefix or len(ids)!=len(prefix)+SETTINGS['count']:
            raise ValueError('sample trace mismatch')
        generated=ids[len(prefix):]
        row.update(modelStep=state['step'],parameters=parameters,
                   generationTokenIds=generated,
                   continuation=tokenizer.decode(generated,skip_special_tokens=False),
                   fullDecoded=raw,
                   fullDecodedWithSpecialTokens=tokenizer.decode(ids,skip_special_tokens=False))
        print(json.dumps(row,ensure_ascii=False,separators=(',',':')),flush=True)

if __name__=='__main__':
    main()
