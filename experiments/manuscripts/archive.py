"""Offline reading edition of all works in the two recorded branches."""
from scribe import *
from html import escape as esc

CSS="""
:root{--ink:#28251d;--accent:#85412a;--rule:#c7b89f}
body{background:#f4efe4;color:var(--ink);margin:0;font:18px/1.6 Georgia,serif}
main,header,nav{max-width:960px;padding:0 5%;margin:auto}
header{padding-top:3rem}h1,h2,h3{font-weight:normal;line-height:1.15}
h1{font-size:clamp(38px,7vw,76px);margin:10px 0 16px;letter-spacing:-.045em}
h2{font-size:36px;margin-bottom:12px}h3{font-size:26px;margin:6px 0 24px}
small,nav,summary{font:600 12px/1.6 system-ui;letter-spacing:.08em;text-transform:uppercase}
small,aside,a,summary{color:var(--accent)}a{text-underline-offset:4px}
nav{background:#f4efe4ee;position:sticky;top:0;padding-block:14px;border-bottom:1px solid var(--rule);display:flex;flex-wrap:wrap;gap:18px}
article{border-top:1px solid var(--rule);padding:26px 0;display:grid;grid-template-columns:1.45fr 1fr;gap:32px}
article,h2,section{scroll-margin-top:100px}
aside{border-left:1px solid var(--rule);padding-left:22px;font-style:italic}
details,footer{font:14px/1.6 system-ui}summary{cursor:pointer}
blockquote{margin:14px 0;font:16px/1.55 Georgia;color:var(--ink);white-space:pre-wrap}
footer{margin:36px 0 90px}p{max-width:62ch}
@media(max-width:650px){article{grid-template-columns:1fr;gap:10px}body{font-size:16px}}
@media print{nav{display:none}article{break-inside:avoid}}
"""

def edition(data):
    yield '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Books of the four houses</title><style>'+CSS+'</style>'
    yield '<header><small>Crownless · Case 400 · ZERO 98</small><h1>Books of the four houses</h1><p>Two histories of the same century. Each author leaves four leaves of verse. Follow a note to the volume its writer held. Page numbers start at one.</p></header>'
    yield '<nav><a href="#events">Original</a><a href="#early_discovery">Early discovery</a>'
    for key,label in [('events','Original'),('early_discovery','Early')]:
        yield f'<a href="#{key}-95">{label} · Mera &amp; Corin</a>'
    yield '</nav><main>'
    for key,g in data.items():
        books={b['uid']:b for b in g['copies']}
        label='Original timeline' if key=='events' else 'Early discovery'
        yield f'<section id="{key}"><h2>{label}</h2>'
        for w in g['works']:
            year=w['year']
            if w==next(u for u in g['works'] if u['year']==year):
                yield f'<h2 id="{key}-{year}">Year {year}</h2>'
            b=books[w['uid']]
            yield f'<article id="{key}-{b["uid"]}"><div><small>{b["uid"]} · {year}</small><h3>{esc(w["author"])}</h3>'
            yield '<p>'+'<br>'.join(map(esc,w['lines']))+'</p>'
            yield '<details><summary>Owners and readers</summary>'
            for t,owner,holder in b['trail']:
                yield f'<div>Year {t} · {esc(owner)} · held by {esc(holder)}</div>'
            for who,log in g['reads'].items():
                hits=[f'{t} / p. {p+1}' for t,uid,p in log if uid==w['uid']]
                if hits: yield f'<p>{esc(who)} · '+', '.join(hits)+'</p>'
            yield '</details></div><aside>'
            n=w['note']
            if n:
                src=books[n['uid']]
                page=n['page']
                title=n['author'] or n['title']
                yield f'<small>Margin · {esc(title)} · p. {page+1}</small><p>{esc(n["text"])}</p>'
                if src['author']:
                    original=next(v for v in g['works'] if v['author']==src['author'])
                    yield f'<a href="#{key}-{original["uid"]}">Go to the manuscript</a>'
                    yield '<blockquote>'+esc(src['lines'][page])+'</blockquote>'
                else:
                    yield '<details><summary>Printed source page</summary><blockquote>'+esc(pages(src['title'])[page])+'</blockquote></details>'
                later=[who for who,log in g['reads'].items() if any(uid==n['uid'] and p==page and t>year for t,uid,p in log)]
                yield '<p><small>Later readers of this page</small><br>'+esc(', '.join(later) or 'None recorded')+'</p>'
            yield '</aside></article>'
        yield '</section>'
    yield '<footer>Year 101 is an added succession step. Authors, works and annotations are simulated. Printed source pages come from William Shakespeare, William Blake and Aleister Crowley in the ZERO literary corpus. All generated text appears in simulation order without editing.</footer></main></html>'

if __name__=='__main__':
    src,dst=map(Path,sys.argv[1:])
    dst.write_text('\n'.join(edition(json.loads(src.read_text()))))
