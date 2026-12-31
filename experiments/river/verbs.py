"""Fit complement selection for perception, recollection and hearsay."""
import re,json,sys,hashlib
from pathlib import Path
from collections import Counter
sources={113:'9e17d9bb140a1c75f20071b11e3d10219a4510f1',45:'7e82cba3be98da27df4024555e45391f8d4f7b1d',1400:'344f6b75b5132d90a96d023b55127b9ea9387130',120:'5489be98377a7b4bac93b55bfb518d17cae6e68b'}
counts={}
for i,h in sources.items():
 raw=(Path(sys.argv[1])/f'{i}.txt').read_bytes()
 assert hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()==h
 s=' '.join(raw.decode().split())
 for verb,link in re.findall(r'\bI (\w+) (that|how) (?:I|the|they|he|she|we)\b',s):
  counts.setdefault(verb,Counter())[link]+=1
print(json.dumps(counts,sort_keys=True))
