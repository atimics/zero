"""Standalone reader for all four held-out checkpoints and their histories."""
import json,sys
from pathlib import Path

root,dest=map(Path,sys.argv[1:])
def records(name):
    with (root/name).open() as f:
        return list(map(json.loads,f))
stories=records('histories.jsonl')[800:]
poems=records('heldout.jsonl')
body="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>The Thousand Tragedies · ZERO</title>
<style>
*{box-sizing:border-box}body{background:#f7f1e5;color:#242a28;margin:auto;max-width:1100px;padding:4vw 5vw 9vh;font:18px/1.55 Georgia,serif}
header,nav,footer,aside{font:14px/1.5 system-ui,sans-serif}header{border-bottom:2px solid;letter-spacing:.17em;display:flex;justify-content:space-between;padding-bottom:12px}
h1{font-size:clamp(36px,6vw,70px);letter-spacing:-.045em;font-weight:400;margin:25px 0 8px;line-height:1.1}h2{font-size:24px;font-weight:400;margin:0 0 16px}
small,summary{color:#903927}nav{display:flex;flex-wrap:wrap;gap:12px;margin:28px 0}select,button{font:inherit;background:transparent;color:inherit;border:1px solid #aca799;border-radius:3px;padding:8px;cursor:pointer}
button[aria-pressed=true]{background:#263c35;color:white}label{display:flex;align-items:center;gap:6px}main{display:grid;grid-template-columns:1.3fr 1fr;gap:45px;border-top:1px solid;padding:30px 0}
article{font-size:clamp(18px,2vw,24px);line-height:1.6}article div:nth-child(even){margin-bottom:.8em}aside{border-left:1px solid #c6bcaa;padding-left:24px}aside div{margin-bottom:8px}
summary{cursor:pointer}details{padding:12px 0;border-top:1px solid #b8af9f}footer{margin-top:28px}
@media(max-width:780px){main{grid-template-columns:1fr;gap:10px}aside{border:none;padding:0}header{font-size:11px}body{padding-top:20px}}
</style>
<header><b>ZERO</b><span>THE THOUSAND TRAGEDIES</span></header>
<h1 id=title></h1><small>Four houses · Four generations · One century</small>
<nav><label>Case <select id=cases></select></label><select aria-label="Opening" id=arm><option value=1>War opening</option><option value=0>Peace opening</option></select><label>Generation</label><span id=buttons></span></nav>
<main><article id=verse></article><aside><h2>Selected events</h2><section id=scenes></section></aside></main>
<details><summary>Compare the two histories, year by year</summary><p>Only the second history opens each sealed deed early. The same opening diplomacy applies to both.</p><aside id=timeline></aside></details>
<footer>All 800 held-out poems appear without edits. The lines follow event themes. They can contradict the record. The simulation uses family histories layered over Crownless conditions. No reader ratings were used.</footer>
<script>
const histories=HISTORIES, outputs=OUTPUTS, el=id=>document.getElementById(id), pick=el('cases'), arm=el('arm'), gens=[1,10,50,100];
let gen=0;
for(let n=400;n<500;n++)pick.add(new Option(n,n));
gens.forEach((n,i)=>{let b=document.createElement('button');b.textContent=n;b.onclick=()=>{gen=i;render()};el('buttons').append(b)});
function row(id,t){let d=document.createElement('div');d.textContent=t;el(id).append(d)}
function render(){
 let ix=(Number(pick.value)-400)*2+Number(arm.value), s=histories[ix], p=outputs[gen*200+ix];
 el('title').textContent=s.houses.join(' · ');
 Array.from(el('buttons').children).forEach((b,i)=>b.setAttribute('aria-pressed',i===gen));
 for(let id of ['verse','scenes','timeline'])el(id).replaceChildren();
 p.lines.forEach(l=>row('verse',l));
 function describe(e){return e.actor+(e.actor===e.target?'':' → '+e.target)+' · '+e.kind+(e.kind==='letter'?' · promise '+(e.truth?'kept':'broken')+', believed '+(e.belief?'kept':'broken'):'')+(e.kind==='secret'?' · promise actually '+(e.truth?'kept':'broken'):'')+(e.reason?' · '+e.reason:'')}
 p.events.forEach(([k,y,a])=>row('scenes','Year '+y+' · '+describe(s.events.find(e=>e.kind===k&&e.year===y&&e.actor===a))));
 for(let y=1;y<=100;y++){let a=s.events.filter(e=>e.year===y).map(describe).join(' / '), b=s.early_discovery.filter(e=>e.year===y).map(describe).join(' / ');if(a||b)row('timeline','Year '+y+' · '+(a||'—')+(a===b?'':'  |  Early discovery · '+(b||'—')))}
}
pick.onchange=arm.onchange=render;render();
</script></html>"""
dest.write_text(body.replace('HISTORIES',json.dumps(stories).replace('</','<\\/')).replace('OUTPUTS',json.dumps(poems).replace('</','<\\/')))
