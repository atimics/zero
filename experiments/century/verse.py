"""Extract conservative verse lines from the pinned ZERO corpus. Python 3.11+.
Usage: python preprocess.py corpus /tmp/verse_enriched.jsonl
"""
import json, re, sys
from collections import Counter
from pathlib import Path

VALID = {"THE TRAGEDY OF HAMLET, PRINCE OF DENMARK", "THE TEMPEST",
         "KING HENRY THE EIGHTH", "THE BOOK OF THEL"}
TEST = {"THE TRAGEDY OF ROMEO AND JULIET", "THE TRAGEDY OF KING LEAR",
        "THE TRAGEDY OF JULIUS CAESAR", "THE MARRIAGE OF HEAVEN AND HELL"}
# Heuristic pronunciation only. Historical meter can contract or expand vowels.
SPECIAL = {"fire":1,"hour":1,"heaven":2,"heavens":2,"love":1,"loves":1,
           "every":2,"ever":2,"even":2,"being":2,"world":1,"our":1,
           "sorrow":2,"power":2,"flowers":2,"flower":2,"o'er":1,"e'er":1,
           "ne'er":1,"thee":1,"thine":1,"desire":2,"quiet":2,"poet":2,
           "one":1,"people":2,"heart":1,"thy":1,"ye":1,"eyes":1,"eye":1,
           "heav'n":1,"their":1,"heav'nly":2,"lion":2,"ruin":2}
def syllables(word):
    if word in SPECIAL:
        return SPECIAL[word]
    w=word.removesuffix("'s")
    w=re.sub("['’]d$","d",w).replace("'","")
    n=len(re.findall(r"[aeiouy]+",w))
    if re.search(r"[^aeiouy]e$",w) and not re.search(r"[^aeiouy]le$",w):
        n-=1
    elif re.search(r"[^aeiouytd]ed$",w):
        n-=1
    elif re.search(r"[^aeiouycszx]es$",w) and not re.search(r"(?:ch|sh|[^aeiouy]l)es$",w):
        n-=1
    return max(n,1)

def sections(source,s):
    # Locations index the bundled Gutenberg transcription, not other editions.
    if source=='blake':
        yield "SONGS OF INNOCENCE",37,562,False
        yield "SONGS OF EXPERIENCE",567,1274,False
        yield "THE BOOK OF THEL",1304,1463,False
        yield "THE MARRIAGE OF HEAVEN AND HELL",1508,1534,False
        return
    titles=[(s.index(t.strip(),57)+1,t.strip()) for t in s[13:57]]
    assert len(titles)==44 and titles==sorted(titles)
    for j,(start,title) in enumerate(titles):
        end=titles[j+1][0]-1 if j+1<len(titles) else len(s)
        play=1<=j<=38
        if play:
            start=next(i+1 for i in range(start,end) if s[i].startswith('SCENE I.'))
        if title=="THE RAPE OF LUCRECE": start=192464
        if title=="VENUS AND ADONIS": start=194623
        yield title,start,end,play

def extract(root):
    seen=set()
    for source in ("shakespeare","blake"):
        s=(root/(source+".txt")).read_text(encoding="utf-8").splitlines()
        for work,lo,hi,play in sections(source,s):
            split="valid" if work in VALID else "test" if work in TEST else "train"
            speaking=False
            for i in range(lo,hi+1):
                raw=s[i-1]
                text=raw.strip()
                if play:
                    if not text or raw[0].isspace() or text.isupper():
                        speaking=text.isupper() and text.endswith('.') and not raw[0].isspace()
                        continue
                    if not speaking: continue
                    # Omit most hard-wrapped prose. A capitalized verse line
                    # normally starts the next physical line of the speech.
                    if i<len(s) and re.match(r"^[a-z]",s[i]): continue
                text=re.sub(r"\s{2,}\d+$","",text).strip()
                if not text or text.isupper() or len(text)>75: continue
                if re.search(r"[\[\]{}_=<>*\d]|\b[A-Z]{3,}\b",text): continue
                if re.match(r"(?i)^(enter|exit|exeunt|scene|act|re-enter|alarum|flourish|sennet|curtain|dramatis|prologue|epilogue|contents|note|finis)\b",text): continue
                if not re.match(r"^[‘’“\"']?[A-Z]",text): continue
                text=text.replace("’","'").replace("‘","'").replace("“",'"').replace("”",'"')
                text=re.sub(r"\s+"," ",text.replace(" & "," and ")).strip()
                words=re.findall(r"[a-z]+(?:'[a-z]+)*",text.lower())
                if not 4<=len(words)<=14 or tuple(words) in seen: continue
                if len(set(words))<3: continue
                n=sum(map(syllables,words))
                if not (6 if play else 4)<=n<=(13 if play else 16): continue
                seen.add(tuple(words))
                yield dict(source=source,work=work,line=i,text=text,tokens=words,
                           syllables=n,terminal=words[-1],split=split)

if __name__=="__main__":
    root,dest=map(Path,sys.argv[1:])
    counts=Counter()
    with dest.open("w",encoding="utf-8") as f:
        for row in extract(root):
            counts[row["source"],row["split"]]+=1
            print(json.dumps(row,ensure_ascii=False,separators=(",",":")),file=f)
    print(sum(counts.values()),counts)
