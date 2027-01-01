#!/usr/bin/env python3
"""Corrective neutral-reference augmentation and fixed causal-invariance diagnostic."""
import argparse
from collections import Counter
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
import grounded_5m as pilot

FAMILIES={
    "train": (("dockyard","Mair",""),("weavery","Kira",""),("chapel","Perrin",""),("registry","Galen","")),
    "validation": (("granary","Tess",""),),
    "test": (("courierhouse","Hale",""),("forge","Lark","")),
    "confirm": (("tollhouse","Wren",""),("observatory","Bryn","")),
}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def extend(history,visible):
    """One legal full order respecting same-reference and observer-view edges."""
    deps={e["id"]:set() for e in history}
    last={}
    for e in history:
        if e["ref"] in last:deps[e["id"]].add(last[e["ref"]])
        last[e["ref"]]=e["id"]
    for a,b in zip(visible,visible[1:]):
        deps[b["id"]].add(a["id"])
    result=[];done=set()
    while len(result)<len(history):
        ready=next((e for e in history if e["id"] not in done and deps[e["id"]]<=done),None)
        if ready is None:raise ValueError("Impossible observation order")
        result.append(ready);done.add(ready["id"])
    if [x for x in result if x["id"] in {v["id"] for v in visible}]!=visible:
        raise ValueError("Observation isn't a legal subsequence")
    return result

def generate_one(family,author,number):
    world=f"neutral-v1:{family}:{number}"
    rng=random.Random(world)
    refs=["entry-"+digest(f"{world}:{k}".encode())[:8] for k in range(5)]
    rng.shuffle(refs)
    assert len(set(refs))==5
    ref,*others=refs
    a={"id":world+":a","kind":"receive","ref":ref}
    b={"id":world+":b","kind":"close","ref":ref}
    groups=[]
    for i,r in enumerate(others):
        kinds=["receive","close"]
        rng.shuffle(kinds)
        groups.append([{"id":f"{world}:d{i}-{j}","kind":k,"ref":r}
                       for j,k in enumerate(kinds)])
    # Random legal interleave of all four independent decoy streams.
    pending=[g.copy() for g in groups];decoys=[]
    while any(pending):
        q=rng.choice([q for q in pending if q]);decoys.append(q.pop(0))
    before=rng.randrange(len(decoys)+1)
    gap=rng.randrange(min(2,len(decoys)-before)+1)
    def history(first,second):
        return decoys[:before]+[first]+decoys[before:before+gap]+[second]+decoys[before+gap:]
    histories=[history(a,b),history(b,a)]
    # Counterbalance reference multiplicities, not just line count.
    # Every three views of a world share [2,2] or [2,1,1].
    if number%4==0:
        selected=rng.choice(groups)
        hidden_selected=sum(rng.sample(groups,2),[])
        hidden_kind="absent"
    elif number%4==2:
        selected=[rng.choice(g) for g in rng.sample(groups,2)]
        g0,g1,g2=rng.sample(groups,3)
        hidden_selected=g0+[rng.choice(g1),rng.choice(g2)]
        hidden_kind="absent"
    else:
        selected=[rng.choice(g) for g in rng.sample(groups,2)]
        # Retain one target event and choose three decoys outside the interval
        # between the two competing events. Both full histories then induce
        # exactly the same partial observation, even when one target is seen.
        outer=decoys[:before]+decoys[before+gap:]
        full=[g for g in groups if all(e in outer for e in g)]
        assert len(full)>=2
        g=rng.choice(full)
        other=rng.choice([e for e in outer if e["ref"]!=g[0]["ref"]])
        retained=a if number%4==1 else b
        hidden_kind="only-"+retained["kind"]
        hidden_selected=g+[other,retained]
    rows=[]
    for source in histories:
        visible=[e for e in source if e in [a,b]+selected]
        row=pilot.record(world,family,author,ref,source,visible)
        row["view"]="observed"
        rows.append(row)
    hidden_view=[e for e in histories[0] if e in hidden_selected]
    assert hidden_view==[e for e in histories[1] if e in hidden_selected]
    hidden=pilot.record(world,family,author,ref,histories[0],hidden_view)
    hidden["view"]=hidden_kind
    rows.append(hidden)
    assert sorted(r["target"] for r in rows)==sorted(pilot.LABELS)
    patterns=[tuple(sorted(Counter(e["ref"] for e in r["visible"]).values())) for r in rows]
    assert len(set(patterns))==1 and all(len(r["visible"])==4 for r in rows)
    return rows

def permute(pair):
    rows=[]
    for row in pair:
        visible=list(row["visible"])
        choices=[i for i in range(len(visible)-1) if visible[i]["ref"]!=visible[i+1]["ref"]]
        if not choices:raise ValueError("No independent adjacent events")
        i=random.Random(f'neutral-v1-permute:{row["world"]}').choice(choices)
        visible[i],visible[i+1]=visible[i+1],visible[i]
        source=extend(row["history"],visible)
        if row["view"]!="observed":
            # Unknown view must remain possible under either target schedule.
            other_source=pair[1]["history"]
            extend(other_source,visible)
        altered=pilot.record(row["world"],row["family"],row["author"],row["document"],source,visible)
        altered["view"]=row["view"]
        altered["original_prompt_sha256"]=row["prompt_sha256"]
        assert altered["target"]==row["target"] and altered["prompt"]!=row["prompt"]
        rows.append(altered)
    return rows

def generate_pairs(split,worlds=8,matched_hidden=True):
    if not matched_hidden:raise ValueError("Neutral pilot requires contrastive objective")
    pairs=[generate_one(family,author,n) for family,author,_ in FAMILIES[split]
           for n in range(worlds)]
    if split=="train":
        # Sample both equivalent visible permutations using the same frozen
        # schedule/compute budget across the matched grounded/shuffled arms.
        return pairs+[permute(pair) for pair in pairs]
    return pairs

def main():
    # Keep the original runner byte-for-byte available for the previous
    # frozen protocol. The wrapper supplies an explicitly hashed data source.
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("--output",type=Path,required=True)
    opts,_=p.parse_known_args()
    pilot.FAMILIES=FAMILIES
    pilot.generate_pairs=generate_pairs
    pilot.main()
    import torch
    from tokenizers import Tokenizer
    from subword_model import create
    directory=opts.output
    meta=json.loads((directory/"metadata.json").read_text())
    results=json.loads((directory/"results.json").read_text())
    original=json.loads((directory/"confirm-pairs.json").read_text())
    variants=[permute(pair) for pair in original]
    token=Tokenizer.from_file(str(pilot.TOKENIZER))
    evidence={"wrapper_sha256":digest(Path(__file__).read_bytes()),
              "pilot_runner_sha256":meta["runner_sha256"],
              "settings":meta["settings"],"confirm_sha256":meta["split_hashes"]["confirm"],
              "variant_sha256":digest(pilot.canonical(variants).encode()),"variants":variants,"scores":{}}
    for arm,path in (("base",pilot.BASE),("shuffled",directory/"shuffled.pt"),("grounded",directory/"grounded.pt")):
        weights_sha=digest(path.read_bytes())
        assert weights_sha==results[arm]["weights_sha256"]
        state=torch.load(path,map_location="cpu",weights_only=True)
        model=create(state["config"]);model.load_state_dict(state["model"]);model.eval()
        scores=pilot.diagnostic_score(torch,model,token,variants,model.context)
        raw=results[arm]["evaluation"]["confirm"]["tasks"]
        previous={r["prompt_sha256"]:r["predicted"] for r in raw["rows"]}
        mapping={r["prompt_sha256"]:r["original_prompt_sha256"] for pair in variants for r in pair}
        changes=sum(row["predicted"]!=previous[mapping[row["prompt_sha256"]]] for row in scores["rows"])
        evidence["scores"][arm]={"weights_sha256":weights_sha,"changed_predictions":changes,
                                 "tasks":scores}
    (directory/"neutral-robustness.json").write_text(json.dumps(evidence,indent=2)+"\n")
    confirmed=results["grounded"]["evaluation"]["confirm"]["tasks"]
    shuffled=results["shuffled"]["evaluation"]["confirm"]["tasks"]
    alt=evidence["scores"]["grounded"]["tasks"]
    alt_control=evidence["scores"]["shuffled"]["tasks"]
    gate={"original_paired_12":confirmed["both_correct"]>=12,
          "original_unknown_15":confirmed["hidden_correct"]>=15,
          "original_margin_4":confirmed["both_correct"]-shuffled["both_correct"]>=4,
          "permuted_paired_12":alt["both_correct"]>=12,
          "permuted_unknown_15":alt["hidden_correct"]>=15,
          "permuted_margin_4":alt["both_correct"]-alt_control["both_correct"]>=4,
          "changed_predictions_at_most_4":evidence["scores"]["grounded"]["changed_predictions"]<=4}
    for split in ("validation","test"):
        delta=(results["grounded"]["evaluation"][split]["literary"]["bits_per_byte"]-
               results["base"]["evaluation"][split]["literary"]["bits_per_byte"])
        gate[split+"_retention_0.01"]=delta<=.010
    gate["all_passed"]=all(gate.values())
    (directory/"neutral-gate.json").write_text(json.dumps(gate,indent=2)+"\n")
    print("robustness", {arm:{"paired":v["tasks"]["both_correct"],"unknown":v["tasks"]["hidden_correct"],
                             "observed":v["tasks"]["observed_correct"],"changes":v["changed_predictions"]}
                         for arm,v in evidence["scores"].items()}, "gate",gate,flush=True)

if __name__=="__main__":main()
