#!/usr/bin/env python3
"""Post-hoc scoring of actual typed Crownless compact packets; no training."""
import argparse,json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import evidence_pointer as e

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--example',type=Path,required=True);p.add_argument('--trained',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 import torch
 from tokenizers import Tokenizer
 from subword_model import create,sample
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 raw=a.example.read_bytes();fixture=json.loads(raw);views=fixture['crownless']
 assert fixture['schema']=='zero.evidence.example/v1' and len(views)==2
 meta=json.loads((a.trained/'metadata.json').read_text());trained=json.loads((a.trained/'results.json').read_text())
 tok=Tokenizer.from_file(str(e.TOKENIZER));ids=e.setup_tokens(tok)
 assert e.sha(e.TOKENIZER.read_bytes())==meta['tokenizer_sha256']
 # Model scores use only the compact prompt; target is used only to ensure
 # a lossless tokenizer boundary, not to select or filter any candidate.
 rows=[{'packet':{'prompt':x['compact']['prompt']},'target':x['oracleReply']} for x in views]
 results={}
 for arm,path in [('base',e.BASE),('shuffled',a.trained/'shuffled.pt'),('pointer',a.trained/'pointer.pt')]:
  weights_hash=e.sha(path.read_bytes());assert weights_hash==trained[arm]['weights_sha256']
  state=torch.load(path,map_location='cpu',weights_only=True);model=create(state['config']);model.load_state_dict(state['model']);model.eval()
  with torch.no_grad():scores,_=e.pointer_scores(torch,model,tok,rows,ids)
  entries=[]
  for view,row,nats in zip(views,rows,scores):
   prompt=row['packet']['prompt'];prefix=tok.encode(prompt).ids
   pred=e.CANDIDATES[int(nats.argmin())]
   full,tokens=sample(model,tok,prompt,count=2,seed=47,return_tokens=True,use_cache=True)
   assert tokens[:len(prefix)]==prefix and len(tokens)==len(prefix)+2
   entries.append({'branch':view['branch'],'bindingHash':view['bindingHash'],'prompt':prompt,'oracle_target':row['target'],'ranked_pointer':pred,
                   'correct':pred==row['target'],'scores':dict(zip(e.CANDIDATES,[float(x) for x in nats])),
                   'raw_sample':tok.decode(tokens[len(prefix):],skip_special_tokens=False),'promptTokenIds':prefix,
                   'generationTokenIds':tokens[len(prefix):],'fullDecoded':full})
  results[arm]={'weights_sha256':weights_hash,'correct':sum(x['correct'] for x in entries),'rows':entries}
 result={'schema':'zero.evidence-pointer-external/v1','scope':'Post-hoc two-view transfer; synthetic model trained only on four actual rows. Crownless pads absent rows with unbound ineligible dummy slots. No checkpoint promotion.',
         'adapter_example_sha256':hashlib.sha256(raw).hexdigest(),'tokenizer_sha256':meta['tokenizer_sha256'],'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'crownless_views':views,'results':results}
 with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print({arm:r['correct'] for arm,r in results.items()})
if __name__=='__main__':main()
