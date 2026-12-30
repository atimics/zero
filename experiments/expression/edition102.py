from html import escape
from pathlib import Path
import json,sys

def edition(data):
    yield """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Learned Expression</title><style>
    body{max-width:1050px;margin:5vw auto;padding:0 5%;background:#faf6ec;color:#252722;font:19px/1.55 Georgia,serif}
    h1,h2{font-weight:400;line-height:1.1}h1{font-size:clamp(38px,6vw,76px);margin:.2em 0}
    small,summary,footer{font:600 12px/1.6 system-ui;letter-spacing:.09em;text-transform:uppercase;color:#8a3d21}
    section{display:grid;grid-template-columns:1fr 1fr;gap:24px;border-top:1px solid #90897b;padding:24px 0}
    summary{cursor:pointer}article{break-inside:avoid}p{max-width:660px}
    @media(max-width:800px){section{display:block}article{margin-bottom:2em}}</style>
    <main><small>Crownless · ZERO 102 · Year 95</small><h1>Learned Expression</h1>
    <p>Two lives, each lived twice. These are the first manuscripts. Open the record beneath each one to compare the draft with the events the writer drew on.</p>"""
    for who,to in [('Mera Rillbank','her unborn child'),('Corin Gannet','Willem Gannet')]:
        yield f'<h2>{who} to {to}</h2><section>'
        for key,label in [('events','Original timeline'),('early_discovery','Early discovery')]:
            b,=[w for w in data[key]['books'] if w['author']==who and w['year']==95]
            yield f'<article><small>{label}</small><p>'+'<br>'.join(map(escape,b['final']))+'</p>'
            yield '<details><summary>Draft and record</summary><p>'+'<br>'.join(map(escape,b['draft']))+'</p>'
            for e in b['plan']:
                yield escape(f"{e.get('year','Aim')} · {e['actor']} · {e['kind']} → {e['target']}")+'<br>'
            yield "<p>Literary sources by line</p>"
            for pair in b["sources"]:
                yield escape(" · ".join(f"{work} {no}" for work,no in pair))+"<br>"
            yield '</details></article>'
        yield '</section>'
    yield '<footer>Case 400 · Arm 1 · Unedited first run</footer></main></html>'

if __name__=='__main__':
    src,dest=map(Path,sys.argv[1:])
    dest.write_text('\n'.join(edition(json.loads(src.read_text()))))
