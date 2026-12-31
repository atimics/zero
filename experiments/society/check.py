"""Compare normalized consecutive runs to novels, archive and read manuscripts."""
import re,sys,json
from pathlib import Path
def runs(s):
 words=re.findall('[a-z]+',s.lower())
 return {' '.join(words[i:i+10]) for i in range(len(words)-9)}
editions=json.loads(Path('experiments/society/first111.json').read_text())
novels=set()
for n in [113,45,120,1400]:
 novels.update(runs((Path(sys.argv[1])/f'{n}.txt').read_text()))
original=set()
for books in json.loads(Path('docs/lives.json').read_text()):
 for b in books: original.update(runs(' '.join(b['final'])))
for ed in editions:
 prior={}
 for work in ed['works']:
  text=runs(work['text'])
  read=set().union(*(prior[author] for author in work['read']))
  prior[work['author']]=text
  print(ed['branch'],work['author'],len(text&novels),len(text&original),len(text&read))
