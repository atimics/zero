#!/usr/bin/env python3
"""Render exact, unsmoothed update losses without comparing unlike objectives."""
import argparse
import html
import json
from pathlib import Path

def render(directories):
    width=840
    height=230*len(directories)+30
    colors={"shuffled":"#9b4dca","grounded":"#168770"}
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Unsmoothed training loss by separate experiment">', '<rect width="100%" height="100%" fill="#fff"/>']
    for index,d in enumerate(directories):
        r=json.loads((d/"results.json").read_text())
        values={arm:r[arm]["loss_history"] for arm in colors}
        n=max(len(x) for x in values.values())
        maximum=max(max(v) for v in values.values())*1.05
        top=index*230+36
        left=80; height_panel=140; plot_width=710
        svg.append(f'<text x="{left}" y="{top-13}" font-family="sans-serif" font-weight="bold" font-size="14">{html.escape(d.name)} (objective differs between experiments)</text>')
        for i in range(5):
            value=i*maximum/4
            y=top+height_panel-(i/4)*height_panel
            svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_width}" y2="{y:.1f}" stroke="#ddd"/>')
            svg.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{value:.2f}</text>')
        for arm,history in values.items():
            points=" ".join(f'{left+plot_width*i/max(1,n-1):.2f},{top+height_panel-height_panel*loss/maximum:.2f}' for i,loss in enumerate(history))
            svg.append(f'<polyline points="{points}" fill="none" stroke="{colors[arm]}" stroke-width="2"/>')
        for x,text in [(left,"1"),(left+plot_width,str(n))]:
            svg.append(f'<text x="{x}" y="{top+height_panel+17}" text-anchor="middle" font-family="sans-serif" font-size="11">{text}</text>')
        svg.append(f'<text x="{left+plot_width/2}" y="{top+height_panel+33}" text-anchor="middle" font-family="sans-serif" font-size="11">update</text>')
        svg.append(f'<text x="{left+10}" y="{top+height_panel+50}" font-family="sans-serif" font-size="12" fill="{colors["grounded"]}">grounded</text>')
        svg.append(f'<text x="{left+90}" y="{top+height_panel+50}" font-family="sans-serif" font-size="12" fill="{colors["shuffled"]}">shuffled</text>')
    return "\n".join(svg+["</svg>"])+"\n"

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories",nargs="+",type=Path)
    args=p.parse_args()
    print(render(args.directories),end="")
