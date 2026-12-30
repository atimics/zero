"""Printable parallel edition. All differences are computed by line index."""
from perform100 import *
from html import escape

STYLE="""
*{box-sizing:border-box}
body{background:#f4f0e6;color:#262923;margin:0;font:18px/1.62 Georgia,serif}
main{max-width:1170px;margin:auto;padding:4vw}
header,article{border-top:1px solid #888678;padding:24px 0}
h1,h2,h3,p{margin:0 0 12px}h1,h2{font-weight:400;line-height:1.12}
h1{font-size:clamp(38px,7vw,80px);letter-spacing:-.05em}
h2{font-size:clamp(28px,4vw,40px);letter-spacing:-.03em}
h3,small,footer{font:600 12px/1.6 system-ui;letter-spacing:.09em;text-transform:uppercase}
small,h3{color:#85502e}header p{max-width:680px}
.columns{display:grid;grid-template-columns:1fr 1fr;gap:3vw;margin:24px 0}
section{border-left:2px solid #b4ae9c;padding-left:16px}
section:last-child{border-color:#6e3918}
.changed{color:#8b3c1b}
footer{padding:16px 0}
@media(max-width:880px){.columns{grid-template-columns:1fr}main{padding:6vw}}
@media print{article{break-inside:avoid}body{font-size:12px}.columns{grid-template-columns:1fr 1fr}}
"""
def edition(data):
    yield '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>The Internal Reader</title><style>'+STYLE+'</style><main>'
    yield '<header><small>Crownless · Year 95 · ZERO 100</small><h1>The Internal Reader</h1><p>Four works in two histories. Each writer read the whole poem back twice after line edits. Rust marks the lines ZERO changed. Wording and punctuation are untouched.</p></header>'
    for branch,d in data.items():
        for w in featured(d):
            label='Original timeline' if branch=='events' else 'Early discovery'
            recipient='her unborn child' if w['role']=='future' else w['recipient']
            yield f'<article><small>{label} · {w["motive"]}</small><h2>{w["author"]} to {recipient}</h2><div class="columns">'
            for field,title in [('draft','First draft'),('final','After revision')]:
                yield '<section><h3>'+title+'</h3>'
                for j,line in enumerate(w[field]):
                    css='changed' if w['draft'][j]!=w['final'][j] else 'kept'
                    yield f'<div class="{css}">{escape(line)}</div>'
                yield '</section>'
            yield '</div></article>'
    yield '<footer>Case 400 · Arm 1 · Complete first run</footer></main></html>'
if __name__=='__main__':
    path,dest=map(Path,sys.argv[1:])
    dest.write_text('\n'.join(edition(json.loads(path.read_text()))))
