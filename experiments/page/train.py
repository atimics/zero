"""Fit a compact prose rhythm model. Store counts, never clauses."""
from collections import Counter,defaultdict
import sys,json,hashlib,re
from pathlib import Path
sources={113:'9e17d9bb140a1c75f20071b11e3d10219a4510f1',45:'7e82cba3be98da27df4024555e45391f8d4f7b1d',1400:'344f6b75b5132d90a96d023b55127b9ea9387130',120:'5489be98377a7b4bac93b55bfb518d17cae6e68b'}
stats=Counter()
length=defaultdict(Counter)
joins=defaultdict(Counter)
starts=defaultdict(Counter)
sizes=Counter()
def bucket(n):return min(5,n//6)
def head(s):
 w=s.strip().split()[0]
 if w in ('i','we','he','she','they','it','you'):return 'p'
 if w in ('at','on','for','in','before','after','under','by','from','with','between','towards','along','across','through','near','over','behind'):return 'l'
 return 'n'
for i,h in sources.items():
 raw=(Path(sys.argv[1])/f'{i}.txt').read_bytes()
 assert hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()==h
 s=raw.decode().replace('\r','').split('*** START OF THIS PROJECT GUTENBERG EBOOK')[1].split('\n',1)[1].split('*** END OF')[0]
 for block in re.split(r'\n\s*\n',s):
  block=re.sub('[“"][^”"]*[”"]',' ',block)
  if any(c in block for c in '“”"'):continue
  sentences=re.split(r'[.!?]+\s+',block.lower().strip())
  sentences=[a for a in sentences if 3<=len(a.split())<=60]
  if not sentences:continue
  stats['paragraphs']+=1
  sizes[min(10,len(sentences))]+=1
  prev='^'
  prevhead='^'
  for sentence in sentences:
   stats['sentences']+=1
   n=len(sentence.split())
   length[prev][bucket(n)]+=1
   starts[prevhead][head(sentence)]+=1
   prevhead=head(sentence)
   prev=bucket(n)
   parts=re.split(r'(,? (?:and|but|while|when|as|until|so|before|after) |; )',sentence)
   for j in range(1,len(parts),2):
    a=parts[j-1].strip()
    b=parts[j+1].strip()
    if not a or not b or min(len(a.split()),len(b.split()))<3:continue
    join=parts[j].strip(', ')
    joins[head(a)+head(b)][join]+=1
    stats['joins']+=1
print(json.dumps(dict(stats=stats,starts=starts,length=length,joins=joins,sizes=sizes),separators=(',',':')))
